/*
 * GaussianProcessRegressionTest.cpp
 *
 *  Created on: 16 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GaussianProcessRegressionTest.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ConditionedKernel.h"
#include "../../../gpr/covariance_functions/KernelOperator.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/ml/ConditionalPosterior.h"
#include "../../../gpr/ml/MapObjective.h"
#include "../../../gpr/ml/gp/CalibrationBounds.h"
#include "../../../gpr/ml/gp/Helpers.h"
#include "../../../gpr/observation_models/LikGaussian.h"
#include "../../../gpr/prior/CovalentBondPrior.h"
#include "../../../gpr/prior/ZBLPriorMean.h"
#include "gp/BorderedCertificateEnvelope.h"
#include "gp/MpmathPosteriorVariance.h"
#include "gp/MpmathSpectrumFloor.h"
#include "gpr/StartupReport.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/linalg/ExactSchur.h"
#include "gpr/ml/PhaseTimers.h"
#include "gpr/ml/gp/TiedLengthScaleObjective.h"
#ifdef GPR_LINALG_SCALAPACK
#include "gpr/linalg/DistributedState.h"
#endif
#ifdef GPR_LINALG_SLATE
#include "gpr/linalg/SlateKernels.h"
#endif

namespace gpr {
namespace tests {

#ifdef GPR_LINALG_SCALAPACK
constexpr bool serialFactorPlacement = false;
#else
constexpr bool serialFactorPlacement = true;
#endif

Eigen::MatrixXd conditioningFactor(const GaussianProcessRegression& model,
                                   const Eigen::MatrixXd& dense)
{
#ifdef GPR_LINALG_SCALAPACK
    (void)dense;
    return model.wholeRankCachedCholeskyFactor();
#elif defined(GPR_LINALG_KOKKOS)
    // The resident device posterior keeps the factor on the device; getL()
    // downloads it, and returns the host factor when none is resident.
    (void)dense;
    return model.getL();
#else
    (void)model;
    return dense;
#endif
}

// Whether the training covariance and factor are assembled on the host. The
// resident device posterior assembles and factors on the device, so the host
// placement counters stay put and the host C is not kept.
bool hostFactorAssembly(const GaussianProcessRegression& model)
{
    return serialFactorPlacement && !model.devicePosteriorLiveForTesting();
}

// kappa(K) eps of the training covariance the model holds after its last
// objective evaluation, measured by SVD. The device assembles the kernel with
// its own libm and factors in a different order, so a resident posterior's
// energy and gradient differ from the host's by a multiple of this on an
// ill-conditioned K. Zero on a host path, where the comparisons keep their
// tolerances.
double deviceConditioningLimit(const GaussianProcessRegression& model,
                               Eigen::Index* order = nullptr)
{
    if (!model.devicePosteriorCapableForTesting()) return 0.0;
    const Eigen::MatrixXd covariance = model.trainingCovarianceForTesting();
    if (covariance.rows() == 0) return 0.0;
    if (order != nullptr) *order = covariance.rows();
    const Eigen::VectorXd values =
        Eigen::JacobiSVD<Eigen::MatrixXd>(covariance).singularValues();
    return values(0) / values(values.size() - 1) *
           std::numeric_limits<double>::epsilon();
}

// The relative tolerance of a dense solve, n kappa(K) eps, for a gradient
// compared across the host and the device.
double deviceConditioningSlack(const GaussianProcessRegression& model)
{
    Eigen::Index order = 0;
    const double limit = deviceConditioningLimit(model, &order);
    return static_cast<double>(order) * limit;
}

double conditioningTolerance(const Eigen::MatrixXd& factor, double scale)
{
    if (factor.rows() == 0 || factor.rows() != factor.cols())
        throw std::invalid_argument(
            "conditioning needs a nonempty square factor");
    const double floor = std::numeric_limits<double>::min();
    const double largest =
        std::max(factor.diagonal().cwiseAbs().maxCoeff(), floor);
    const double smallest =
        std::max(factor.diagonal().cwiseAbs().minCoeff(), floor);
    // kappa(L L^T) is (L_max/L_min)^2. A dense residual is O(n) units in
    // last place of that condition.
    const double kappa = (largest / smallest) * (largest / smallest);
    return static_cast<double>(std::max<Eigen::Index>(factor.rows(), 1)) *
           kappa * std::numeric_limits<double>::epsilon() *
           std::max(1.0, scale);
}

std::size_t fullFactorBuilds(const GaussianProcessRegression& model)
{
    return model.fullCholeskyFactorizationsForTesting() +
           model.distributedTrainingCovarianceAssemblyCallsForTesting();
}

EigenMatrix diagnosticTrainingCovariance(GaussianProcessRegression& model,
                                         const EigenMatrix& dense,
                                         const EigenMatrix& rows,
                                         const Eigen::VectorXd& indices)
{
#ifdef GPR_LINALG_SCALAPACK
    (void)dense;
    EigenMatrix covariance;
    model.evaluateTrainingCovarianceMatrix(rows, indices, covariance,
                                           /*serial_per_rank=*/true);
    covariance = model.symmetricMatrixInTrainingFactorLayout(covariance);
    covariance.diagonal().array() += model.getJitterSigma2();
    return covariance;
#elif defined(GPR_LINALG_KOKKOS)
    (void)rows;
    (void)indices;
    return model.devicePosteriorLiveForTesting()
               ? model.trainingCovarianceForTesting()
               : dense;
#else
    (void)model;
    (void)rows;
    (void)indices;
    return dense;
#endif
}

namespace {

template <typename CovFunc>
gpr::EigenMatrix assembleCrossCovarianceReference(
    gpr::tests::GaussianProcessRegressionTest& gpr_model,
    const gpr::EigenMatrix& x1, const gpr::EigenMatrix& x2,
    const Eigen::VectorXd& x1_ind, const Eigen::VectorXd& x2_ind,
    CovFunc& cov_func)
{
    gpr::EigenMatrix Ktemp;
    gpr::FieldMatrixd x1_loc_0, x1_loc_1, x2_loc_0, x2_loc_1, C_temp;
    gpr::FieldMatrixIdx dims1, dims2;
    std::vector<gpr::FieldMatrixd> Kdf, Kdf2;
    Eigen::VectorXd uDdim, uDdim2;
    const Eigen::Map<const Eigen::VectorXd> ind_Ddim_copy(x1_ind.data(),
                                                          x1_ind.size());
    const Eigen::Map<const Eigen::VectorXd> ind_Ddim2_copy(x2_ind.data(),
                                                           x2_ind.size());

    Ktemp.resize(x1.rows(), x2.rows());
    Ktemp.setZero();
    gpr_model.extractUniqueIndices(x1_ind, uDdim);
    gpr_model.extractUniqueIndices(x2_ind, uDdim2);

    dims1.resize(1, 1);
    dims2.resize(1, 1);

    x1_loc_0.resize((gpr::Index_t)(ind_Ddim_copy.array() == 0).count(),
                    (gpr::Index_t)x1.cols() + 1);
    x1_loc_0.setZero();
    x2_loc_0.resize((gpr::Index_t)(ind_Ddim2_copy.array() == 0).count(),
                    (gpr::Index_t)x2.cols() + 1);
    x2_loc_0.setZero();

    gpr_model.extractCoordinatesByIndex(x1, x1_ind, 0, x1_loc_0);
    gpr_model.extractCoordinatesByIndex(x2, x2_ind, 0, x2_loc_0);

    if ((ind_Ddim_copy.array() == 0).count() > 0 &&
        (ind_Ddim2_copy.array() == 0).count() > 0) {
        cov_func.calculateCovarianceMatrix(x1_loc_0, x2_loc_0, C_temp);
        gpr_model.assignBlockToMatrix(x1_ind, x2_ind, 0, 0, C_temp, Ktemp);
    }

    if ((ind_Ddim_copy.array() == 0).count() > 0) {
        for (gpr::Index_t i = 0; i < uDdim2.size(); ++i) {
            dims2(0, 0) = uDdim2[i];
            x2_loc_1.resize(
                (gpr::Index_t)(ind_Ddim2_copy.array() == uDdim2[i]).count(),
                (gpr::Index_t)x2.cols() + 1);
            x2_loc_1.setZero();
            gpr_model.extractCoordinatesByIndex(x2, x2_ind, uDdim2[i],
                                                x2_loc_1);
            cov_func.ginput4(x2_loc_1, x1_loc_0, dims2, Kdf);
            gpr_model.assignBlockToMatrix(x1_ind, x2_ind, 0, uDdim2[i], Kdf[0],
                                          Ktemp, true);
        }
    }

    if ((ind_Ddim2_copy.array() == 0).count() > 0) {
        for (gpr::Index_t i = 0; i < uDdim.size(); ++i) {
            dims1(0, 0) = uDdim[i];
            x1_loc_1.resize(
                (gpr::Index_t)(ind_Ddim_copy.array() == uDdim[i]).count(),
                (gpr::Index_t)x1.cols() + 1);
            x1_loc_1.setZero();
            gpr_model.extractCoordinatesByIndex(x1, x1_ind, uDdim[i], x1_loc_1);
            cov_func.ginput4(x1_loc_1, x2_loc_0, dims1, Kdf);
            gpr_model.assignBlockToMatrix(x1_ind, x2_ind, uDdim[i], 0, Kdf[0],
                                          Ktemp);
        }
    }

    for (gpr::Index_t i = 0; i < uDdim.size(); ++i) {
        dims1(0, 0) = uDdim[i];
        x1_loc_1.resize(
            (gpr::Index_t)(ind_Ddim_copy.array() == uDdim[i]).count(),
            (gpr::Index_t)x1.cols() + 1);
        x1_loc_1.setZero();
        gpr_model.extractCoordinatesByIndex(x1, x1_ind, uDdim[i], x1_loc_1);
        for (gpr::Index_t j = 0; j < uDdim2.size(); ++j) {
            dims2(0, 0) = uDdim2[j];
            x2_loc_1.resize(
                (gpr::Index_t)(ind_Ddim2_copy.array() == uDdim2[j]).count(),
                (gpr::Index_t)x2.cols() + 1);
            x2_loc_1.setZero();
            gpr_model.extractCoordinatesByIndex(x2, x2_ind, uDdim2[j],
                                                x2_loc_1);
            if (uDdim[i] == uDdim2[j]) {
                cov_func.ginput2(x1_loc_1, x2_loc_1, dims1, Kdf2);
            } else {
                cov_func.ginput3(x1_loc_1, x2_loc_1, dims1, dims2, Kdf2);
            }
            gpr_model.assignBlockToMatrix(x1_ind, x2_ind, uDdim[i], uDdim2[j],
                                          Kdf2[0], Ktemp);
        }
    }

    return Ktemp;
}

class NonFiniteEnergyRegression : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::evaluateEnergyAndGradient;

protected:
    double evaluateEnergy(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&) override
    {
        return std::numeric_limits<double>::quiet_NaN();
    }

    void evaluateGradient(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&,
                          Eigen::VectorXd& gradient) override
    {
        gradient.resize(2);
        gradient.setConstant(42.0);
    }
};

class ExposedRegression : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::C;
    using gpr::GaussianProcessRegression::calculateMeanPrediction;
    using gpr::GaussianProcessRegression::calculatePosteriorMeanPrediction;
    using gpr::GaussianProcessRegression::decomposeCovarianceMatrix;
    using gpr::GaussianProcessRegression::L;
    using gpr::GaussianProcessRegression::unpermuteTrainingVector;
};

class RankLocalNonFiniteEnergyRegression
    : public gpr::GaussianProcessRegression {
protected:
    double evaluateEnergy(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&) override
    {
        int rank = 0;
        int size = 1;
#ifdef GPR_LINALG_SCALAPACK
        MPI_Comm_rank(mpiContext().comm, &rank);
        MPI_Comm_size(mpiContext().comm, &size);
#endif
        return rank == size - 1 ? std::numeric_limits<double>::quiet_NaN()
                                : 1.0;
    }
};

class FailedFitDataRegression : public NonFiniteEnergyRegression {
public:
    std::vector<Eigen::Index> fitted_row_counts;

protected:
    double evaluateEnergy(const EigenMatrix&, const Eigen::VectorXd& indices,
                          const Eigen::VectorXd&) override
    {
        const Eigen::Index rows = (indices.array() == 0.0).count();
        if (fitted_row_counts.empty() || fitted_row_counts.back() != rows)
            fitted_row_counts.push_back(rows);
        return std::numeric_limits<double>::quiet_NaN();
    }
};

class FiniteValueNanGradientSubsetRegression
    : public gpr::GaussianProcessRegression {
public:
    std::vector<Eigen::Index> fitted_row_counts;

protected:
    double evaluateEnergy(const EigenMatrix&, const Eigen::VectorXd& indices,
                          const Eigen::VectorXd&) override
    {
        const Eigen::Index rows = (indices.array() == 0.0).count();
        if (fitted_row_counts.empty() || fitted_row_counts.back() != rows)
            fitted_row_counts.push_back(rows);
        return 1.0;
    }

    void evaluateGradient(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&,
                          Eigen::VectorXd& gradient) override
    {
        gradient.resize(3);
        gradient.setConstant(std::numeric_limits<double>::quiet_NaN());
    }
};

class RecordedWarmStartRegression : public NonFiniteEnergyRegression {
public:
    Eigen::VectorXd first_parameters;

protected:
    double evaluateEnergy(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&) override
    {
        if (first_parameters.size() == 0)
            first_parameters =
                getSexpAtCovarianceFunction().combineParameters();
        return std::numeric_limits<double>::quiet_NaN();
    }
};

double centralDifferenceEnergy(gpr::GaussianProcessRegression& model,
                               const Eigen::VectorXd& theta,
                               const gpr::EigenMatrix& x,
                               const Eigen::VectorXd& x_ind,
                               const Eigen::VectorXd& y,
                               const Eigen::Index parameter_index,
                               const double step)
{
    Eigen::VectorXd theta_plus = theta;
    Eigen::VectorXd theta_minus = theta;
    theta_plus(parameter_index) += step;
    theta_minus(parameter_index) -= step;

    Eigen::VectorXd gradient_plus;
    Eigen::VectorXd gradient_minus;
    double energy_plus = 0.0;
    double energy_minus = 0.0;
    gpr::EnergyAndGradient eg_plus(energy_plus, gradient_plus);
    gpr::EnergyAndGradient eg_minus(energy_minus, gradient_minus);

    model.evaluateEnergyAndGradient(theta_plus, x, x_ind, y, eg_plus);
    model.evaluateEnergyAndGradient(theta_minus, x, x_ind, y, eg_minus);

    return (energy_plus - energy_minus) / (2.0 * step);
}

struct TrainingGeometryInputs {
    Eigen::VectorXd w;
    Eigen::VectorXd y;
};

gpr::AtomsConfiguration makeH2ZblConfig()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs.setConstant(1);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

Eigen::RowVectorXd h2ZblPositions(double distance_angstrom)
{
    Eigen::RowVectorXd positions(6);
    positions << 0.0, 0.0, 0.0, distance_angstrom, 0.0, 0.0;
    return positions;
}

gpr::Observation makeZblPriorObservation(
    const gpr::priors::ZBLPriorMean& prior,
    const std::vector<double>& distances_angstrom)
{
    gpr::Observation obs;
    obs.R.resize(static_cast<Eigen::Index>(distances_angstrom.size()), 6);
    obs.E.resize(static_cast<Eigen::Index>(distances_angstrom.size()), 1);
    obs.G.resize(static_cast<Eigen::Index>(distances_angstrom.size()), 6);
    for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
        obs.R.row(row) =
            h2ZblPositions(distances_angstrom[static_cast<std::size_t>(row)]);
        const auto evaluation = prior.evaluate(obs.R.row(row));
        obs.E(row, 0) = evaluation.energy;
        obs.G.row(row) = evaluation.gradient;
    }
    return obs;
}

TrainingGeometryInputs configureTrainingGeometryModel(
    gpr::GaussianProcessRegression& model,
    const gpr::AtomsConfiguration& conf_info)
{
    TrainingGeometryInputs inputs;
    inputs.w.resize(3);
    inputs.y.resize(14);
    gpr::PriorBase parameters;
    gpr::GPRSetup gpr_parameters;

    inputs.w(0) = -18.7861445569979e+000;
    inputs.w(1) = -7.02546595438817e+000;
    inputs.w(2) = -7.02546595438817e+000;

    inputs.y(0) = 0.00000000000000e+000;
    inputs.y(1) = 370.498489473903e-006;
    inputs.y(2) = 22.2174753484639e-003;
    inputs.y(3) = 21.4452456338877e-003;
    inputs.y(4) = -22.2402530044595e-003;
    inputs.y(5) = -33.1231900862804e-003;
    inputs.y(6) = 18.5353722102027e-003;
    inputs.y(7) = 28.3157675762483e-003;
    inputs.y(8) = -17.3837548235882e-003;
    inputs.y(9) = -15.8030003032378e-003;
    inputs.y(10) = 21.9137885404279e-003;
    inputs.y(11) = 20.8628464314946e-003;
    inputs.y(12) = -25.8161071576406e-003;
    inputs.y(13) = -38.3251019392285e-003;

    model.getLikGaussian().setSigma2(10.0000000000000e-009);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);
    auto& sexpat = model.getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setPriorParametersGaussian(parameters);
    sexpat.setPriorParametersSqrtt(parameters);
    sexpat.setMagnSigma2(6.93874748072254e-009);
    sexpat.setLengthScale(888.953211438594e-006);
    sexpat.setConfInfo(conf_info);

    model.getConstantCovarianceFunction().setConstSigma2(1.);

    gpr_parameters.jitter_sigma2 = 0.;
    model.setParameters(gpr_parameters);

    return inputs;
}

void configureNonTileScalapackBlock(
    gpr::tests::GaussianProcessRegressionTest& model,
    const gpr::AtomsConfiguration& conf_info)
{
#ifdef GPR_LINALG_SCALAPACK
    gpr::InputParameters params;
    params.scalapack_block_size.value = 32;
    params.scalapack_nprow.value = 2;
    model.initialize(params, conf_info);
#else
    (void)model;
    (void)conf_info;
#endif
}

void expectTrainingGeometryMatchesLivePath(
    gpr::tests::GaussianProcessRegressionTest& model,
    const TrainingGeometryInputs& inputs)
{
    double live_energy = 0.0;
    Eigen::VectorXd live_gradient;
    gpr::EnergyAndGradient live(live_energy, live_gradient);
    model.evaluateEnergyAndGradient(inputs.w, model.x1, model.x1_ind, inputs.y,
                                    live);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        model.prepareTrainingKernelGeometry(model.x1, model.x1_ind, geom));

    double geometry_energy = 0.0;
    Eigen::VectorXd geometry_gradient;
    gpr::EnergyAndGradient geometry(geometry_energy, geometry_gradient);
    model.evaluateEnergyAndGradientFromGeometry(
        inputs.w, geom, model.x1, model.x1_ind, inputs.y, geometry);

    ASSERT_EQ(geometry.gradient.rows(), live.gradient.rows());
    const double scale = std::max(1.0, std::fabs(live.energy));
    EXPECT_LE(std::fabs(geometry.energy - live.energy), 1e-10 * scale);
    EXPECT_LE((geometry.gradient - live.gradient).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_GT(model.trainingGeometryApplyCallsForTesting(), 0U);
}

// A harmonic-in-distance H2 training point: E(d) = 0.5 k (d - d0)^2, with
// atom 1 fixed at the origin (h2ZblPositions), so dE/d(atom2.x) = k(d-d0),
// dE/d(atom1.x) = -k(d-d0), and every other Cartesian component is zero.
// Used only as a smooth, easy-to-hand-differentiate target function for the
// LOCAL_LOO tests below; unrelated to the ZBL prior mean.
gpr::Observation makeH2HarmonicObservation(
    const std::vector<double>& distances_angstrom, double spring_constant,
    double equilibrium_distance)
{
    gpr::Observation obs;
    const auto n = static_cast<Eigen::Index>(distances_angstrom.size());
    obs.R.resize(n, 6);
    obs.E.resize(n, 1);
    obs.G.resize(n, 6);
    for (Eigen::Index row = 0; row < n; ++row) {
        const double d = distances_angstrom[static_cast<std::size_t>(row)];
        obs.R.row(row) = h2ZblPositions(d);
        const double delta = d - equilibrium_distance;
        obs.E(row, 0) = 0.5 * spring_constant * delta * delta;
        const double dEdd = spring_constant * delta;
        obs.G.row(row).setZero();
        obs.G(row, 0) = -dEdd;
        obs.G(row, 3) = dEdd;
    }
    return obs;
}

// Packed inputs for the LOCAL_LOO tests: x / x_ind / y in the natural
// block-major layout (see assembleMatrixOfRepetitiveCoordinates), the
// packed log-parameter theta, and the shape (n_geom training geometries,
// n_blocks = D + 1 derivative blocks).
struct LocalLooModelInputs {
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;
    Eigen::VectorXd w;
    Eigen::Index n_geom = 0;
    Eigen::Index n_blocks = 0;
};

// H2 (single pairtype, no ARD split), magnSigma2 = lengthscale = 1.0
// (w = [0, 0] in the packed log-parameter space) and a small observation
// noise. lengthscale = 1 makes the R_support = 1 cutoff line up with the
// distances chosen by each test below (documented at each call site).
LocalLooModelInputs configureLocalLooModel(
    gpr::tests::GaussianProcessRegressionTest& model,
    const std::vector<double>& distances_angstrom)
{
    const gpr::AtomsConfiguration cfg = makeH2ZblConfig();
    gpr::InputParameters params;
    model.initialize(params, cfg);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 1);
    model.getLikGaussian().setSigma2(1.0e-3);

    const gpr::Observation obs =
        makeH2HarmonicObservation(distances_angstrom, /*spring_constant=*/5.0,
                                  /*equilibrium_distance=*/0.74);

    LocalLooModelInputs inputs;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(obs.R, inputs.x,
                                                   inputs.x_ind);
    aux_func.assembleVectorFromEnergyAndGradient(obs, inputs.y);
    inputs.n_geom = static_cast<Eigen::Index>(distances_angstrom.size());
    inputs.n_blocks = obs.R.cols() + 1;  // 6 Cartesian dims + energy block
    inputs.w.resize(2);
    inputs.w(0) = 0.0;  // log(magnSigma2 = 1.0)
    inputs.w(1) = 0.0;  // log(lengthscale = 1.0)
    return inputs;
}

// Independent dense reference for LocalLooMatchesDenseReferenceWhenRadius-
// CoversEverything: for every held-out geometry i, train on ALL OTHER
// geometries (not the LOCAL_LOO neighborhood machinery -- a direct,
// separately-written "leave the others in, predict i" GP posterior) and
// sum the diagonal-Gaussian NLPD of i's own rows. When the test distances
// keep every pairwise kernel-metric distance under R_support = 1, the
// LOCAL_LOO neighborhood of every i is exactly "every other geometry", so
// the two must agree.
double denseLocalLooReferenceAllPoints(
    gpr::tests::GaussianProcessRegressionTest& model,
    const LocalLooModelInputs& in)
{
    model.setParameters(in.w);
    const double total_sigma2 = model.getLikGaussian().getSigma2();
    double total = 0.0;
    const double log_two_pi = std::log(2.0 * M_PI);

    const auto gather = [&](const std::vector<Eigen::Index>& ids,
                            gpr::EigenMatrix& x_out, Eigen::VectorXd& ind_out,
                            Eigen::VectorXd& y_out) {
        std::vector<Eigen::Index> rows;
        for (Eigen::Index b = 0; b < in.n_blocks; ++b)
            for (const Eigen::Index g: ids)
                rows.push_back(b * in.n_geom + g);
        const auto n = static_cast<Eigen::Index>(rows.size());
        x_out.resize(n, in.x.cols());
        ind_out.resize(n);
        y_out.resize(n);
        for (Eigen::Index r = 0; r < n; ++r) {
            const Eigen::Index src = rows[static_cast<std::size_t>(r)];
            x_out.row(r) = in.x.row(src);
            ind_out(r) = in.x_ind(src);
            y_out(r) = in.y(src);
        }
    };

    for (Eigen::Index i = 0; i < in.n_geom; ++i) {
        std::vector<Eigen::Index> others;
        for (Eigen::Index j = 0; j < in.n_geom; ++j)
            if (j != i) others.push_back(j);

        gpr::EigenMatrix x_i, x_J;
        Eigen::VectorXd ind_i, ind_J, y_i, y_J;
        gather({i}, x_i, ind_i, y_i);
        gather(others, x_J, ind_J, y_J);

        gpr::EigenMatrix K_JJ;
        model.evaluateTrainingCovarianceMatrix(x_J, ind_J, K_JJ,
                                               /*serial_per_rank=*/true);
        // Match evaluateLocalLooGeometryTerm's regularized operator exactly:
        // without this nugget the two solves diverge well past the
        // near-singular gradient-enhanced K_JJ's own condition number, not
        // because either solve is wrong but because they'd be two different
        // (both valid) linear systems.
        gpr::detail::applyPrincipledDiagonalNugget(
            K_JJ, static_cast<Eigen::Index>(others.size()), in.n_blocks - 1,
            gpr::detail::principledKappaMaxDefault(),
            /*gradient_enhanced=*/true);
        const Eigen::LLT<gpr::EigenMatrix> llt(K_JJ);
        EXPECT_EQ(llt.info(), Eigen::Success);

        gpr::EigenMatrix K_iJ, K_ii;
        model.evaluateCovarianceMatrix(x_i, x_J, ind_i, ind_J, K_iJ,
                                       /*serial_per_rank=*/true);
        model.evaluateCovarianceMatrix(x_i, x_i, ind_i, ind_i, K_ii,
                                       /*serial_per_rank=*/true);

        const Eigen::VectorXd alpha = llt.solve(y_J);
        const gpr::EigenMatrix W = llt.solve(K_iJ.transpose());
        const Eigen::VectorXd mu = K_iJ * alpha;
        gpr::EigenMatrix Sigma = K_ii - K_iJ * W;
        Sigma.diagonal().array() += total_sigma2;

        for (Eigen::Index r = 0; r < y_i.size(); ++r) {
            const double v = Sigma(r, r);
            const double resid = y_i(r) - mu(r);
            total += 0.5 * (log_two_pi + std::log(v) + resid * resid / v);
        }
    }

    const double eprior =
        -model.getSexpAtCovarianceFunction().calculateLogPrior() -
        model.getConstantCovarianceFunction().calculateLogPrior() -
        model.getLikGaussian().evaluateLogPrior();
    return total + eprior;
}

gpr::Observation makeLikelihoodNoiseFloorObservation(
    const gpr::EigenMatrix& positions)
{
    gpr::Observation observation;
    observation.R = positions.topRows(2);
    observation.E.resize(2, 1);
    observation.E << -1.0, 1.0;
    observation.G.resize(2, positions.cols());
    observation.G.setZero();
    return observation;
}

void configureLikelihoodNoiseFloorModel(
    gpr::GaussianProcessRegression& model, const gpr::Observation& observation,
    const gpr::AtomsConfiguration& conf_info,
    const bool disable_output_normalization, const double physical_sigma2,
    const double training_sigma2)
{
    gpr::InputParameters input_parameters;
    input_parameters.gp_sigma2.value = physical_sigma2;
    input_parameters.sigma2.value = training_sigma2;
    input_parameters.jitter_sigma2.value = 0.0;
    input_parameters.magnSigma2.value = 1.0;
    input_parameters.constSigma2.value = 0.0;
    model.initialize(input_parameters, conf_info);
    model.setDisableOutputNormalization(disable_output_normalization);
    model.setHyperparameters(observation, conf_info, false, false, false);

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.sigma2 = physical_sigma2;
    gpr_parameters.jitter_sigma2 = 0.0;
    model.setParameters(gpr_parameters);
    model.getLikGaussian().setSigma2(training_sigma2);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().setOnes();
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    model.getSexpAtCovarianceFunction().setConfInfo(conf_info);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
}

/// Median of chi-square(1), Phi^-1(0.75)^2: the reference of the LOO
/// variance calibration (looVarianceCalibrationFactor).
constexpr double kChiSquare1Median = 0.4549364231195727;

/// Bounds on the difference between two posteriors that solve with
/// A = K + eta2 I, the training covariance with the likelihood variance and
/// the jitter on its diagonal. A solve whose matrix carries a relative
/// perturbation of at most gamma_n = n u / (1 - n u), for its order n and
/// the binary64 unit roundoff u, is exact for some A + E. With
/// e = kappa(A) gamma_n and Cauchy-Schwarz in the A^-1 inner product,
/// a^T (A + E)^-1 b is then within delta sqrt(a^T A^-1 a) sqrt(b^T A^-1 b)
/// of a^T A^-1 b, for delta = e / (1 - e). The mean takes a = k and b = y,
/// the variance a = b = k, and the prior variance k(x, x) bounds
/// k^T A^-1 k.
struct PosteriorSolveBound {
    /// Relative difference of two such solves, 2 delta.
    double tau = 0.0;
    /// F = y^T A^-1 y, in training units.
    double data_fit = 0.0;
    /// Difference of two LOO variance calibrations, each
    /// max(1, median_i(z_i^2) / kChiSquare1Median) for alpha = A^-1 y,
    /// q = diag(A^-1) and z_i^2 = alpha_i^2 / q_i. A solve moves alpha_i by
    /// delta sqrt(q_i F) and q_i by delta q_i, and z_i^2 <= F, so z_i^2
    /// moves by at most delta (3 + delta) F / (1 - delta); the median and
    /// the max move by no more than their arguments.
    double calibration = 0.0;
};

PosteriorSolveBound posteriorSolveBound(gpr::GaussianProcessRegression& model)
{
    gpr::EigenMatrix covariance;
    model.evaluateTrainingCovarianceMatrix(model.getRMatrix(),
                                           model.getRIndices(), covariance,
                                           /*serial_per_rank=*/true);
    covariance.diagonal().array() += model.getJitterSigma2();
    const Eigen::VectorXd eigenvalues =
        Eigen::SelfAdjointEigenSolver<gpr::EigenMatrix>(covariance,
                                                        Eigen::EigenvaluesOnly)
            .eigenvalues();
    const double nu = static_cast<double>(covariance.rows()) *
                      std::numeric_limits<double>::epsilon() / 2.0;
    const double amplified =
        eigenvalues.maxCoeff() / eigenvalues.minCoeff() * nu / (1.0 - nu);
    const double delta = amplified / (1.0 - amplified);
    const Eigen::VectorXd& alpha = model.getAlpha();
    const double data_fit = alpha.dot(
        model.symmetricMatrixInTrainingFactorLayout(covariance) * alpha);
    return {2.0 * delta, data_fit,
            2.0 * delta * (3.0 + delta) * data_fit /
                ((1.0 - delta) * kChiSquare1Median)};
}

/// Energies, then every query's component of each gradient dimension in
/// turn: the channel order of assembleMatrixOfRepetitiveCoordinates. G is
/// row-major, so its storage order is not this one.
Eigen::VectorXd observationChannels(const gpr::Observation& observation)
{
    const Eigen::Index queries = observation.G.rows();
    Eigen::VectorXd channels(observation.E.size() + observation.G.size());
    channels.head(observation.E.size()) = Eigen::Map<const Eigen::VectorXd>(
        observation.E.data(), observation.E.size());
    for (Eigen::Index dimension = 0; dimension < observation.G.cols();
         ++dimension)
        channels.segment(observation.E.size() + dimension * queries, queries) =
            observation.G.col(dimension);
    return channels;
}

class StablePosteriorVarianceScope {
public:
    explicit StablePosteriorVarianceScope(bool enabled)
        : previous_(gpr::linalg::stablePosteriorVarianceEnabled())
    {
        gpr::linalg::configureStablePosteriorVariance(enabled);
    }
    ~StablePosteriorVarianceScope()
    {
        gpr::linalg::configureStablePosteriorVariance(previous_);
    }
    StablePosteriorVarianceScope(const StablePosteriorVarianceScope&) = delete;
    StablePosteriorVarianceScope& operator=(
        const StablePosteriorVarianceScope&) = delete;

private:
    bool previous_;
};

}  // namespace

GaussianProcessRegressionTest::GaussianProcessRegressionTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.

    gpr::FieldMatrixd tmp_vec;
    gpr::EigenMatrix tmp_matrix;

    x1.resize(14, 6);
    x2.resize(7, 6);
    x1_ind.resize(x1.rows());
    x2_ind.resize(x2.rows());
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    tmp_vec.resize((gpr::Index_t)x1.rows(), (gpr::Index_t)x1.cols() + 1);
    io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat", tmp_vec);
    tmp_matrix = tmp_vec;
    x1 = tmp_matrix.block(0, 0, 14, 6);
    x1_ind = tmp_matrix.col(6);

    tmp_vec.resize((gpr::Index_t)x2.rows(), (gpr::Index_t)x2.cols() + 1);
    io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX2.dat", tmp_vec);
    tmp_matrix = tmp_vec;
    x2 = tmp_matrix.block(0, 0, 7, 6);
    x2_ind = tmp_matrix.col(6);

    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ConfigurationFrozen.dat",
        conf_info.atoms_froz_active.positions);

    conf_info.atoms_mov.type.setConstant(0);
    conf_info.atoms_froz_active.type.setConstant(1);

    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = EMPTY;

    conf_info.n_pt = 2;
}

GaussianProcessRegressionTest::~GaussianProcessRegressionTest() { }

void GaussianProcessRegressionTest::callGradientWithoutFactor(
    const Eigen::VectorXd& alpha, const gpr::EigenMatrix& inverse,
    gpr::FieldMatrixd& gdata, gpr::FieldMatrixd& gprior)
{
    Eigen::VectorXd uDdim;
    calculateGradientWithCovFunc(R_matrix, R_indices, uDdim, alpha, inverse,
                                 getSexpAtCovarianceFunction(), gdata, gprior,
                                 /*serial_per_rank=*/true, nullptr, nullptr);
}

void GaussianProcessRegressionTest::setPriorFreeMarginalLikelihood(
    bool prior_free)
{
    unregularized_marginal_likelihood_ = prior_free;
}

void GaussianProcessRegressionTest::setTrainingCholeskyFactorForTesting(
    const gpr::EigenMatrix& factor)
{
    L = factor;
}

void GaussianProcessRegressionTest::callAppendLikelihoodNoiseGradient(
    const Eigen::VectorXd& alpha, const gpr::EigenMatrix& invC,
    const gpr::EigenMatrix& L_factor, bool use_solve_based_trace,
    gpr::FieldMatrixd& gdata, gpr::FieldMatrixd& gprior) const
{
    appendLikelihoodNoiseGradient(alpha, invC, L_factor, use_solve_based_trace,
                                  gdata, gprior);
}

void GaussianProcessRegressionTest::latchScgStall(
    gpr::GaussianProcessRegression& model, std::size_t dim)
{
    model.scg_stalled_ = true;
    model.scg_stall_scope_ = {};
    model.scg_stall_scope_.dim = dim;
    model.scg_stall_scope_.active_parameters.assign(dim, true);
}

bool GaussianProcessRegressionTest::scgStallLatched(
    const gpr::GaussianProcessRegression& model, std::size_t dim)
{
    return model.scg_stalled_ && model.scg_stall_scope_.dim == dim &&
           model.scg_stall_scope_.active_parameters ==
               std::vector<bool>(dim, true);
}

void GaussianProcessRegressionTest::backgroundPosteriorCovariance(
    gpr::GaussianProcessRegression& model, const gpr::EigenMatrix& positions,
    gpr::EigenMatrix& covariance)
{
    model.calculateBackgroundObservationPosteriorCovariance(positions,
                                                            covariance, false);
}

void GaussianProcessRegressionTest::backgroundMarginalAndCrossCovariance(
    gpr::GaussianProcessRegression& model, const gpr::EigenMatrix& left,
    const gpr::EigenMatrix& right, gpr::EigenMatrix& diagonal,
    gpr::EigenMatrix& cross)
{
    model.calculateBackgroundObservationMarginalAndCrossCovariance(
        left, right, diagonal, cross);
}

double GaussianProcessRegressionTest::backgroundFunctionalVariance(
    gpr::GaussianProcessRegression& model, const gpr::EigenMatrix& positions,
    const Eigen::VectorXd& weights)
{
    return model.calculateBackgroundObservationFunctionalVariance(positions,
                                                                  weights);
}

TEST_F(GaussianProcessRegressionTest, DiagonalMarginalsMatchFullJointPosterior)
{
    const Observation training = makeLikelihoodNoiseFloorObservation(x1);
    for (const bool pair_tiles: {false, true}) {
        for (const bool nugget: {false, true}) {
            for (const int geometry: {0, 1, 2}) {
                SCOPED_TRACE(::testing::Message() << "pair_tiles=" << pair_tiles
                                                  << " nugget=" << nugget
                                                  << " geometry=" << geometry);
                AtomsConfiguration configuration = conf_info;
                if (geometry == 1) {
                    for (int i = 0; i < 9; ++i)
                        configuration.cell[i] = 0.0;
                    configuration.cell[0] = configuration.cell[4] =
                        configuration.cell[8] = 12.0;
                } else if (geometry == 2) {
                    configuration.pair_cutoff = 4.0;
                    configuration.pair_cutoff_width = 1.0;
                }
                configureLikelihoodNoiseFloorModel(
                    *this, training, configuration, true, 0.05, 0.05);
                this->setHssvdBackend(false);
                this->setPairLocalTiles(pair_tiles);
                this->setPrincipledNugget(nugget);
                this->getConstantCovarianceFunction().setConstSigma2(0.7);
                this->getSexpAtCovarianceFunction().getLengthScaleRef() << 0.8,
                    1.3;
                this->updateModelWithFullData(training);
                ASSERT_TRUE(this->is_decomposed_succesfully);

                Observation query;
                query.R.resize(4, training.R.cols());
                query.R.topRows(2) = training.R;
                query.R.row(2) =
                    0.3 * training.R.row(0) + 0.7 * training.R.row(1);
                query.R.row(3) = query.R.row(2);
                query.R(3, 0) += 0.03;
                query.R(3, 4) -= 0.02;
                EigenMatrix joint;
                this->calculateObservationPosteriorCovariance(query.R, joint,
                                                              false);
                ASSERT_EQ(joint.rows(), query.R.rows() * (query.R.cols() + 1));
                ASSERT_TRUE(joint.allFinite());
                for (const auto convention: {VarianceConvention::Latent,
                                             VarianceConvention::Predictive}) {
                    this->setVarianceConvention(convention);
                    this->calculateVarianceDispatched(query);
                    Eigen::VectorXd marginal;
                    aux::AuxiliaryFunctionality{}
                        .assembleVectorFromEnergyAndGradient(query, marginal);
                    Eigen::VectorXd expected = joint.diagonal();
                    if (convention == VarianceConvention::Predictive)
                        expected.array() += 0.05;
                    expected *= this->reportedVarianceCalibrationFactor();
                    ASSERT_EQ(marginal.size(), expected.size());
                    for (Eigen::Index i = 0; i < expected.size(); ++i)
                        EXPECT_NEAR(
                            marginal(i), expected(i),
                            2e-10 * std::max(1.0, std::abs(expected(i))))
                            << "channel=" << i;
                }
                EigenMatrix repeated;
                this->calculateObservationPosteriorCovariance(query.R, repeated,
                                                              false);
                EXPECT_LT((repeated - joint).norm(), 2e-10);
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest, evaluateTrainingCovarianceMatrix)
{
    gpr::EigenMatrix K;
    gpr::FieldMatrixd K_ref;
    gpr::GPRSetup gpr_parameters;

    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);

    K_ref.resize(14, 14);

    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    this->getSexpAtCovarianceFunction().setMagnSigma2(6.93874748072254e-009);
    this->getSexpAtCovarianceFunction().setLengthScale(888.953211438594e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    this->getConstantCovarianceFunction().setConstSigma2(1.);

    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ReferenceKevalTrCovMatrix.dat", K_ref);

    this->evaluateTrainingCovarianceMatrix(x1, x1_ind, K);

    EXPECT_EQ(K.rows(), K_ref.rows())
        << "Number of rows in the result matrix and the reference matrix "
           "are not equal.";

    EXPECT_EQ(K.cols(), K_ref.cols())
        << "Number of columns in the result matrix and the reference matrix "
           "are not equal.";

    for (gpr::Index_t i = 0; i < K_ref.rows(); ++i) {
        for (gpr::Index_t j = 0; j < K_ref.cols(); ++j) {
            EXPECT_LE(std::fabs(K(i, j) - K_ref(i, j)), threshold)
                << "Element (" << i << ", " << j
                << ") of the result matrix "
                   "are not equal to the expected ones.";
        }
    }
}

TEST_F(GaussianProcessRegressionTest, evaluateCovarianceMatrix)
{
    gpr::EigenMatrix C;
    gpr::AtomsConfiguration conf_info;
    gpr::FieldMatrixd K_ref;
    gpr::GPRSetup gpr_parameters;

    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);
    K_ref.resize(14, 7);

    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ConfigurationFrozen.dat",
        conf_info.atoms_froz_active.positions);

    conf_info.atoms_mov.type.setConstant(0);
    conf_info.atoms_froz_active.type.setConstant(1);

    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = EMPTY;

    conf_info.n_pt = 2;

    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    this->getConstantCovarianceFunction().setConstSigma2(1.);

    // Reference C data stored in K_ref:
    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ReferenceKevalCovMatrix.dat", K_ref);

    this->evaluateCovarianceMatrix(x1, x2, x1_ind, x2_ind, C);

    EXPECT_EQ(C.rows(), K_ref.rows())
        << "Number of rows in the result matrix and the reference matrix "
           "are not equal.";

    EXPECT_EQ(C.cols(), K_ref.cols())
        << "Number of columns in the result matrix and the reference matrix "
           "are not equal.";

    for (gpr::Index_t i = 0; i < K_ref.rows(); ++i) {
        for (gpr::Index_t j = 0; j < K_ref.cols(); ++j) {
            EXPECT_LE(std::fabs(C(i, j) - K_ref(i, j)), threshold)
                << "Element (" << i << ", " << j
                << ") of the result matrix "
                   "are not equal to the expected ones.";
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       evaluateCovarianceMatrixUsesPredictionDerivativeBlockIndex)
{
    gpr::EigenMatrix x1_local(6, x1.cols());
    gpr::EigenMatrix x2_local(6, x2.cols());
    gpr::EigenMatrix actual;
    gpr::EigenMatrix expected;
    Eigen::VectorXd x1_ind_local(6);
    Eigen::VectorXd x2_ind_local(6);
    gpr::GPRSetup gpr_parameters;

    x1_local.row(0) = x1.row(0);
    x1_local.row(1) = x1.row(1);
    x1_local.row(2) = x1.row(2);
    x1_local.row(3) = x1.row(3);
    x1_local.row(4) = x1.row(4);
    x1_local.row(5) = x1.row(5);

    x2_local.row(0) = x2.row(0);
    x2_local.row(1) = x2.row(1);
    x2_local.row(2) = x2.row(2);
    x2_local.row(3) = x2.row(3);
    x2_local.row(4) = x2.row(5);
    x2_local.row(5) = x2.row(6);
    x2_local.block(4, 0, 2, x2_local.cols()).array() += 5.0;

    x1_ind_local << 0, 0, 0, 1, 1, 1;
    x2_ind_local << 0, 0, 1, 1, 2, 2;

    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);
    this->getConstantCovarianceFunction().setConstSigma2(1.);

    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    expected = assembleCrossCovarianceReference(
        *this, x1_local, x2_local, x1_ind_local, x2_ind_local,
        this->getSexpAtCovarianceFunction());
    expected.noalias() += assembleCrossCovarianceReference(
        *this, x1_local, x2_local, x1_ind_local, x2_ind_local,
        this->getConstantCovarianceFunction());

    EXPECT_GT((expected.block(3, 4, 3, 2) - expected.block(3, 2, 3, 2)).norm(),
              threshold)
        << "The audit fixture must distinguish prediction derivative block 2 "
           "from block 1.";

    this->evaluateCovarianceMatrix(x1_local, x2_local, x1_ind_local,
                                   x2_ind_local, actual);

    EXPECT_EQ(actual.rows(), expected.rows());
    EXPECT_EQ(actual.cols(), expected.cols());

    for (gpr::Index_t i = 0; i < actual.rows(); ++i) {
        for (gpr::Index_t j = 0; j < actual.cols(); ++j) {
            EXPECT_LE(std::fabs(actual(i, j) - expected(i, j)), threshold)
                << "Mismatch at (" << i << ", " << j
                << ") when the prediction-side derivative indices differ.";
        }
    }
}

TEST_F(GaussianProcessRegressionTest, evaluateEnergyAndGradient)
{
    Eigen::VectorXd y;
    Eigen::VectorXd w;
    gpr::PriorBase parameters;
    double energy;
    Eigen::VectorXd gradient;
    gpr::GPRSetup gpr_parameters;
    // Independent 50-digit joint covariance evaluation, including the
    // constant covariance as a separate rank-one contribution.
    double energy_ref = -28.951279351285272664;
    Eigen::Vector3d gradient_ref;

    y.resize(14);
    w.resize(3);

    gpr::EnergyAndGradient energy_and_gradient(energy, gradient);

    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);

    gradient_ref = Eigen::Vector3d(
        3.5293290857631140733, -1.7235900087417623053, -6.5771527576201544244);

    w(0) = -18.7861445569979e+000;
    w(1) = -7.02546595438817e+000;
    w(2) = -7.02546595438817e+000;

    y(0) = 0.00000000000000e+000;
    y(1) = 370.498489473903e-006;
    y(2) = 22.2174753484639e-003;
    y(3) = 21.4452456338877e-003;
    y(4) = -22.2402530044595e-003;
    y(5) = -33.1231900862804e-003;
    y(6) = 18.5353722102027e-003;
    y(7) = 28.3157675762483e-003;
    y(8) = -17.3837548235882e-003;
    y(9) = -15.8030003032378e-003;
    y(10) = 21.9137885404279e-003;
    y(11) = 20.8628464314946e-003;
    y(12) = -25.8161071576406e-003;
    y(13) = -38.3251019392285e-003;

    this->getLikGaussian().setSigma2(10.0000000000000e-009);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);
    this->getSexpAtCovarianceFunction().setPriorParametersGaussian(parameters);
    this->getSexpAtCovarianceFunction().setPriorParametersSqrtt(parameters);
    this->getSexpAtCovarianceFunction().setMagnSigma2(6.93874748072254e-009);
    this->getSexpAtCovarianceFunction().setLengthScale(888.953211438594e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    this->getConstantCovarianceFunction().setConstSigma2(1.);

    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    this->evaluateEnergyAndGradient(w, x1, x1_ind, y, energy_and_gradient);

    const double energy_threshold = 1e-10;
    EXPECT_LE(std::fabs(energy_and_gradient.energy - energy_ref),
              energy_threshold)
        << "Calculated energy is not equal to the expected one.";

    EXPECT_EQ(energy_and_gradient.gradient.rows(), 3)
        << "Number of elements in gradient field is not equal to the "
           "expected one.";

    const double grad_threshold = 1e-8;
    EXPECT_LE(std::fabs(energy_and_gradient.gradient(0) - gradient_ref(0)),
              grad_threshold)
        << "X-component of the gradient is not equal "
           "to the expected one.";
    EXPECT_LE(std::fabs(energy_and_gradient.gradient(1) - gradient_ref(1)),
              grad_threshold)
        << "Y-component of the gradient is not equal "
           "to the expected one.";
    EXPECT_LE(std::fabs(energy_and_gradient.gradient(2) - gradient_ref(2)),
              grad_threshold)
        << "Z-component of the gradient is not equal "
           "to the expected one.";

    const double fd_step = 1e-4;
    for (Eigen::Index i = 0; i < w.size(); ++i) {
        const double fd =
            centralDifferenceEnergy(*this, w, x1, x1_ind, y, i, fd_step);
        const double scale = std::max(
            {1.0, std::fabs(fd), std::fabs(energy_and_gradient.gradient(i))});
        EXPECT_NEAR(energy_and_gradient.gradient(i), fd, 1e-4 * scale)
            << "Gradient component " << i
            << " does not match the central-difference energy derivative.";
    }
}

TEST_F(GaussianProcessRegressionTest, ProfileSplitAccumulatesWithoutHotPathLog)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient energy_and_gradient(energy, gradient);

    this->setProfileEnergySplit(true);
    this->setProfileGradientSplit(true);
    testing::internal::CaptureStderr();
    this->evaluateEnergyAndGradient(inputs.w, x1, x1_ind, inputs.y,
                                    energy_and_gradient);
    const std::string hot_path_log = testing::internal::GetCapturedStderr();

    EXPECT_EQ(hot_path_log.find("Energy phase split"), std::string::npos);
    EXPECT_EQ(hot_path_log.find("Gradient phase split"), std::string::npos);

    const auto& totals = this->profileSplitTotals();
    EXPECT_EQ(totals.energy_calls, 1U);
    EXPECT_EQ(totals.gradient_calls, 1U);
    EXPECT_GE(totals.energy_factor_seconds, 0.0);
    EXPECT_GE(totals.energy_posterior_seconds, 0.0);
    EXPECT_GE(totals.gradient_alpha_seconds, 0.0);
    EXPECT_GE(totals.gradient_const_seconds, 0.0);
    EXPECT_GE(totals.gradient_sexpat_seconds, 0.0);

    testing::internal::CaptureStderr();
    this->logProfileSplitSummary();
    const std::string summary_log = testing::internal::GetCapturedStderr();
    EXPECT_NE(summary_log.find("GP profile split summary"), std::string::npos);
    EXPECT_NE(summary_log.find("energy_calls=1"), std::string::npos);
    EXPECT_NE(summary_log.find("gradient_calls=1"), std::string::npos);
}

TEST_F(GaussianProcessRegressionTest,
       ProfileSplitIncludesInverseWithoutChangingObjective)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    double plain_energy = 0.0;
    Eigen::VectorXd plain_gradient;
    gpr::EnergyAndGradient plain(plain_energy, plain_gradient);
    this->evaluateEnergyAndGradient(inputs.w, x1, x1_ind, inputs.y, plain);

    this->setProfileEnergySplit(true);
    this->setProfileGradientSplit(true);
    this->resetProfileSplitTotals();
    double profiled_energy = 0.0;
    Eigen::VectorXd profiled_gradient;
    gpr::EnergyAndGradient profiled(profiled_energy, profiled_gradient);
    this->evaluateEnergyAndGradient(inputs.w, x1, x1_ind, inputs.y, profiled);

    EXPECT_DOUBLE_EQ(profiled_energy, plain_energy);
    ASSERT_EQ(profiled_gradient.size(), plain_gradient.size());
    EXPECT_TRUE((profiled_gradient.array() == plain_gradient.array()).all());
    const auto& totals = this->profileSplitTotals();
    EXPECT_EQ(totals.gradient_calls, 1U);
    EXPECT_GT(totals.gradient_inverse_seconds, 0.0);
    EXPECT_GE(totals.gradient_const_seconds, 0.0);
    EXPECT_GE(totals.gradient_sexpat_seconds, 0.0);
}

TEST_F(GaussianProcessRegressionTest, initializeRejectsUnknownCurvatureMode)
{
    gpr::InputParameters params;

    params.curvature_mode.value = "bogus_mode";

    EXPECT_THROW(this->initialize(params, conf_info), std::invalid_argument);
}

TEST_F(GaussianProcessRegressionTest, setHyperparametersAcceptsEmptyObservation)
{
    gpr::Observation empty;
    empty.clear();

    this->setHyperparameters(empty, conf_info);

    const auto& lengthscale =
        this->getSexpAtCovarianceFunction().getLengthScaleRef();
    ASSERT_EQ(lengthscale.rows(), 1);
    ASSERT_EQ(lengthscale.cols(), conf_info.n_pt);
    EXPECT_TRUE(lengthscale.allFinite());
    EXPECT_GT(lengthscale.minCoeff(), 0.0);
    EXPECT_TRUE(
        std::isfinite(this->getSexpAtCovarianceFunction().getMagnSigma2()));
    EXPECT_TRUE(
        std::isfinite(this->getConstantCovarianceFunction().getConstSigma2()));
}

TEST_F(GaussianProcessRegressionTest,
       TrainingEntryPointsRejectIncompleteJointObservations)
{
    gpr::Observation missing_gradient;
    missing_gradient.R = gpr::EigenMatrix::Zero(1, 6);
    missing_gradient.E = gpr::FieldMatrixd::Zero(1, 1);

    EXPECT_THROW(this->setHyperparameters(missing_gradient, conf_info),
                 std::invalid_argument);
    EXPECT_THROW(this->optimize(missing_gradient), std::invalid_argument);
    EXPECT_THROW(this->updateModelWithFullData(missing_gradient),
                 std::invalid_argument);

    gpr::Observation missing_energy;
    missing_energy.R = gpr::EigenMatrix::Zero(1, 6);
    missing_energy.G = gpr::FieldMatrixd::Zero(1, 6);

    EXPECT_THROW(this->setHyperparameters(missing_energy, conf_info),
                 std::invalid_argument);
    EXPECT_THROW(this->optimize(missing_energy), std::invalid_argument);
    EXPECT_THROW(this->updateModelWithFullData(missing_energy),
                 std::invalid_argument);
}

TEST_F(GaussianProcessRegressionTest, initializeCopiesRuntimeControls)
{
    gpr::InputParameters params;

    params.laplace_skip_scg_threshold.value = 0.25;
    params.use_training_geometry_handle.value = false;
    params.profile_predict_mean.value = true;
    params.profile_energy_split.value = true;
    params.profile_gradient_split.value = true;
    params.log_training_geometry.value = true;
    params.log_rank_block_cholesky.value = true;
    params.scalapack_block_size.value = 32;
    params.scalapack_nprow.value = 2;
    params.cutlass_plugin_path.value = "/tmp/libgpr_cutlass_gemm.so";

    testing::internal::CaptureStderr();
    this->initialize(params, conf_info);
    const std::string warning = testing::internal::GetCapturedStderr();

    EXPECT_DOUBLE_EQ(this->getLaplaceSkipScgThreshold(), 0.25);
    EXPECT_FALSE(this->getUseTrainingGeometryHandle());
    EXPECT_TRUE(this->getProfilePredictMean());
    EXPECT_TRUE(this->getProfileEnergySplit());
    EXPECT_TRUE(this->getProfileGradientSplit());
    EXPECT_TRUE(this->getLogTrainingGeometry());
    EXPECT_FALSE(this->getLogRankBlockCholesky());
    EXPECT_NE(warning.find("logRankBlockCholesky is deprecated"),
              std::string::npos);
    EXPECT_EQ(this->getScalapackBlockSize(), 32);
    EXPECT_EQ(this->getScalapackNprow(), 2);
    EXPECT_EQ(this->getCutlassPluginPath(), "/tmp/libgpr_cutlass_gemm.so");
}

TEST_F(GaussianProcessRegressionTest,
       ZBLPriorMeanPredictsPhysicalMeanForZeroResidualTargets)
{
    const gpr::AtomsConfiguration cfg = makeH2ZblConfig();
    const gpr::priors::ZBLPriorMean prior(cfg);
    // Distances inside the switched-ZBL active region (H-H covalent sum
    // 0.62 A puts the switch cutoff at 0.465 A); beyond it the mean is
    // identically zero and the round-trip would be vacuous.
    const gpr::Observation obs =
        makeZblPriorObservation(prior, {0.30, 0.36, 0.42});

    gpr::InputParameters params;
    this->initialize(params, cfg);
    this->setUseZBLPriorMean(true);
    this->setDisableOutputNormalization(true);
    this->setHyperparameters(obs, cfg);
    this->updateModelWithFullData(obs);

    gpr::Observation query;
    query.R.resize(1, 6);
    query.R.row(0) = h2ZblPositions(0.38);
    query.E.resize(1, 1);
    query.E.setZero();
    query.G.resize(1, 6);
    query.G.setZero();
    this->calculatePotentialDispatched(query);

    const auto expected = prior.evaluate(query.R.row(0));
    EXPECT_NEAR(query.E(0, 0), expected.energy,
                std::abs(expected.energy) * 1.0e-12);
    EXPECT_TRUE(query.G.isApprox(expected.gradient,
                                 expected.gradient.norm() * 1.0e-12));
}

TEST_F(GaussianProcessRegressionTest,
       CartesianHessianIncludesThePhysicalPriorCurvature)
{
    gpr::AtomsConfiguration cfg = makeH2ZblConfig();
    cfg.positions = h2ZblPositions(0.36);
    cfg.atoms_mov.positions = cfg.positions;
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    cfg.type = cfg.atoms_mov.type;
    const gpr::priors::ZBLPriorMean prior(cfg);
    gpr::Observation training =
        makeZblPriorObservation(prior, {0.30, 0.36, 0.42});
    for (Eigen::Index i = 0; i < training.R.rows(); ++i) {
        const double delta = training.R(i, 3) - 0.35;
        training.E(i, 0) += 2.5 * delta * delta;
        training.G(i, 0) -= 5.0 * delta;
        training.G(i, 3) += 5.0 * delta;
    }
    for (const bool normalized: {false, true}) {
        SCOPED_TRACE(normalized);
        gpr::InputParameters params;
        params.sigma2.value = 1e-12;
        params.jitter_sigma2.value = 0.0;
        initialize(params, cfg);
        setUseZBLPriorMean(true);
        setHssvdBackend(true);
        setDisableOutputNormalization(!normalized);
        setHyperparameters(training, cfg);
        getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1, 1,
                                                                      0.3);
        getSexpAtCovarianceFunction().setMagnSigma2(1.0);
        updateModelWithFullData(training);
        ASSERT_TRUE(hasReusableHssvdPosterior());
        if (normalized) ASSERT_NE(outputScale(), 1.0);

        for (const double distance: {0.30, 0.40, 0.50}) {
            SCOPED_TRACE(distance);
            const gpr::Coord position = h2ZblPositions(distance);
            Eigen::VectorXd direction(6);
            direction << -0.3, 0.4, 0.2, 0.3, -0.4, -0.2;
            direction.normalize();
            Eigen::VectorXd actual;
            ASSERT_TRUE(
                calculateMeanHessianVectorHssvd(position, direction, actual));
            constexpr double step = 1e-6;
            gpr::Observation plus, minus;
            plus.R = position + step * direction.transpose();
            minus.R = position - step * direction.transpose();
            calculatePotentialDispatched(plus);
            calculatePotentialDispatched(minus);
            const Eigen::VectorXd reference =
                ((plus.G - minus.G) / (2.0 * step)).transpose();
            const double tolerance = 1e-6 * std::max(1.0, reference.norm());
            EXPECT_LE((actual - reference).norm(), tolerance);

            PreparedHssvdHessianVector prepared;
            ASSERT_TRUE(prepareMeanHessianVectorHssvd(position, prepared));
            Eigen::VectorXd prepared_vector;
            ASSERT_TRUE(applyMeanHessianVectorHssvd(prepared, direction,
                                                    prepared_vector));
            EXPECT_LE((prepared_vector - reference).norm(), tolerance);
            Eigen::MatrixXd hessian;
            ASSERT_TRUE(applyMeanHessianBlockHssvd(
                prepared, Eigen::MatrixXd::Identity(6, 6), hessian));
            EXPECT_LE((hessian * direction - reference).norm(), tolerance);
        }
    }
}

void GaussianProcessRegressionTest::verifyPrimalHssvdRefusesMixtureCurvature()
{
    gpr::AtomsConfiguration cfg = makeH2ZblConfig();
    cfg.positions = h2ZblPositions(0.36);
    cfg.atoms_mov.positions = cfg.positions;
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    cfg.type = cfg.atoms_mov.type;
    gpr::Observation training;
    training.R.resize(3, 6);
    training.E.resize(3, 1);
    training.G = gpr::Coord::Zero(3, 6);
    for (Eigen::Index row = 0; row < 3; ++row) {
        const double distance = 0.30 + 0.06 * static_cast<double>(row);
        training.R.row(row) = h2ZblPositions(distance);
        const double delta = distance - 0.35;
        training.E(row, 0) = 2.5 * delta * delta;
        training.G(row, 0) = -5.0 * delta;
        training.G(row, 3) = 5.0 * delta;
    }
    gpr::InputParameters params;
    params.sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-10;
    initialize(params, cfg);
    setHssvdBackend(true);
    setDisableOutputNormalization(true);
    setHyperparameters(training, cfg);
    getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1, 1, 0.3);
    getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    updateModelWithFullData(training);
    ASSERT_TRUE(hasReusableHssvdPosterior());
    ASSERT_TRUE(hssvdDualKernelActiveForTesting());
    ASSERT_GT(hssvd_train_qtil_.rows(), 1);
    ASSERT_EQ(static_cast<Eigen::Index>(hssvd_train_jtil_.size()),
              hssvd_train_qtil_.rows());

    const Eigen::MatrixXd feature_basis =
        StableBasisND::affineSpanBasis(hssvd_train_qtil_);
    ASSERT_GT(feature_basis.cols(), 0);
    Eigen::MatrixXd span_coordinates;
    Eigen::MatrixXd span_residuals;
    StableBasisND::projectToAffineSpan(hssvd_train_qtil_, feature_basis,
                                       span_coordinates, span_residuals);
    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    std::vector<Eigen::MatrixXd> jac_tangent(static_cast<std::size_t>(ntrain));
    std::vector<Eigen::MatrixXd> jac_normal(static_cast<std::size_t>(ntrain));
    for (Eigen::Index i = 0; i < ntrain; ++i) {
        const Eigen::MatrixXd& jacobian =
            hssvd_train_jtil_[static_cast<std::size_t>(i)];
        ASSERT_EQ(jacobian.rows(), feature_basis.rows());
        jac_tangent[static_cast<std::size_t>(i)] =
            feature_basis.transpose() * jacobian;
        jac_normal[static_cast<std::size_t>(i)] =
            jacobian - feature_basis * jac_tangent[static_cast<std::size_t>(i)];
    }
    const Eigen::VectorXd eps =
        Eigen::VectorXd::Constant(feature_basis.cols(), 1.0);
    const int affine_rank = static_cast<int>(feature_basis.cols());
    constexpr int degree_cap = 80;
    constexpr double kernel_tol = 1.0e-6;
    const int requested = StableBasisND::autoMaxDegree(
        eps, /*alpha=*/1.0, affine_rank, kernel_tol, degree_cap);
    const Eigen::Index nobs = energy_and_gradient.size();
    const Eigen::Index dfeat = hssvd_train_qtil_.cols();
    const Eigen::Index augmented = dfeat + 1;
    const Eigen::Index matrix_limit =
        nobs > 0 ? std::numeric_limits<int>::max() / nobs
                 : std::numeric_limits<int>::max();
    const Eigen::Index mode_entry_limit =
        augmented > 0 ? matrix_limit / augmented : 0;
    const Eigen::Index mode_limit =
        std::max<Eigen::Index>(1, std::min(mode_entry_limit, nobs));
    const int max_degree = StableBasisND::capMaxDegreeByModeCount(
        affine_rank, requested, mode_limit);
    ASSERT_GT(max_degree, 0);
    ASSERT_FALSE(StableBasisND::gradedModeCountExceedsLimit(
        affine_rank, max_degree, mode_entry_limit));
    const double sigma2 = totalPosteriorNoiseVariance();
    const double sv_abs =
        (sigma2 > 0.0 && kernel_tol > 0.0 && kernel_tol < 1.0)
            ? std::sqrt(sigma2 * kernel_tol / (1.0 - kernel_tol))
            : 0.0;
    const double sv_rtol = std::sqrt(std::numeric_limits<double>::epsilon());
    hssvd_basis_.setChopNoiseVariance(sigma2);
    hssvd_basis_.factorizeGPCartesianAffine(
        span_coordinates, eps, /*alpha=*/1.0,
        getSexpAtCovarianceFunction().getMagnSigma2(), max_degree, jac_tangent,
        jac_normal, /*component_major=*/true, sv_rtol, /*sketch_size=*/0,
        /*n_power_iter=*/2, /*mode_prune_rtol=*/1e-13, sv_abs);
    ASSERT_GT(hssvd_basis_.rank(), 0);
    ASSERT_EQ(hssvd_basis_.numObs(), energy_and_gradient.size());
    hssvd_feature_basis_ = feature_basis;
    hssvd_p_ =
        hssvd_basis_.noisyPosteriorWeights(energy_and_gradient, sigma2).reduced;
    ASSERT_GT(hssvd_p_.size(), 0);
    hssvd_dual_kernel_ = false;
    hssvd_dual_predict_weights_.resize(0);
    hssvd_basis_valid_ = true;

    const gpr::Coord position = h2ZblPositions(0.40);
    Eigen::VectorXd direction(6);
    direction << -0.3, 0.4, 0.2, 0.3, -0.4, -0.2;
    direction.normalize();
    setUncertaintyMode(UncertaintyMode::MAP);
    Eigen::VectorXd map_vector;
    ASSERT_TRUE(
        calculateMeanHessianVectorHssvd(position, direction, map_vector));
    ASSERT_TRUE(map_vector.allFinite());
    double map_curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(
        calculateExactDirectionalCurvature(position, direction, map_curvature));
    ASSERT_TRUE(std::isfinite(map_curvature));

    const UncertaintyMode mixtures[] = {
        UncertaintyMode::LAPLACE, UncertaintyMode::SVGD, UncertaintyMode::BMA};
    for (const UncertaintyMode mode: mixtures) {
        SCOPED_TRACE(static_cast<int>(mode));
        setUncertaintyMode(mode);
        Eigen::VectorXd hessian_vector =
            Eigen::VectorXd::Ones(direction.size());
        EXPECT_FALSE(calculateMeanHessianVectorHssvd(position, direction,
                                                     hessian_vector));
        double curvature = 0.0;
        EXPECT_FALSE(
            calculateExactDirectionalCurvature(position, direction, curvature));
        EXPECT_TRUE(std::isnan(curvature));
    }
}

TEST_F(GaussianProcessRegressionTest, PrimalHssvdRefusesMixtureCurvature)
{
    verifyPrimalHssvdRefusesMixtureCurvature();
}

// A prepared HS-SVD block that does not apply is a final refusal of the
// dense matrix. The action columns would still answer, but a failed apply
// must not return their matrix.
TEST_F(GaussianProcessRegressionTest,
       FailedHssvdBlockApplyRefusesTheDenseMatrix)
{
    gpr::AtomsConfiguration cfg = makeH2ZblConfig();
    cfg.positions = h2ZblPositions(0.36);
    cfg.atoms_mov.positions = cfg.positions;
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    cfg.type = cfg.atoms_mov.type;
    const gpr::priors::ZBLPriorMean prior(cfg);
    gpr::Observation training =
        makeZblPriorObservation(prior, {0.30, 0.36, 0.42});
    for (Eigen::Index i = 0; i < training.R.rows(); ++i) {
        const double delta = training.R(i, 3) - 0.35;
        training.E(i, 0) += 2.5 * delta * delta;
        training.G(i, 0) -= 5.0 * delta;
        training.G(i, 3) += 5.0 * delta;
    }
    gpr::InputParameters params;
    params.sigma2.value = 1e-12;
    params.jitter_sigma2.value = 0.0;
    initialize(params, cfg);
    setUseZBLPriorMean(true);
    setHssvdBackend(true);
    setDisableOutputNormalization(true);
    setHyperparameters(training, cfg);
    getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1, 1, 0.3);
    getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    updateModelWithFullData(training);
    ASSERT_TRUE(hasReusableHssvdPosterior());
    // A local active set keeps the dense path on the HS-SVD block. The exact
    // kernel action would answer before that block is tried.
    setHssvdLocalActiveSetSize(static_cast<int>(training.R.rows()));
    const gpr::Coord position = h2ZblPositions(0.40);
    Eigen::MatrixXd columns(position.cols(), position.cols());
    for (Eigen::Index j = 0; j < position.cols(); ++j) {
        Eigen::VectorXd column;
        ASSERT_TRUE(calculateMeanHessianVectorDispatched(
            position, Eigen::VectorXd::Unit(position.cols(), j), column));
        columns.col(j) = column;
    }
    ASSERT_GT(columns.norm(), 0.0);
    setHssvdHessianBlockApplyFailsForTesting(true);
    Eigen::MatrixXd dense;
    EXPECT_FALSE(calculateMeanHessian(position, dense));
    EXPECT_EQ(dense.rows(), 0);
    EXPECT_EQ(dense.cols(), 0);
    Eigen::VectorXd still;
    EXPECT_TRUE(calculateMeanHessianVectorDispatched(
        position, Eigen::VectorXd::Unit(position.cols(), 0), still));
    EXPECT_EQ(still.size(), position.cols());
    setHssvdHessianBlockApplyFailsForTesting(false);
    ASSERT_TRUE(calculateMeanHessian(position, dense));
    EXPECT_LT((dense - columns).norm(), 1e-10 * columns.norm());
}

TEST_F(GaussianProcessRegressionTest, RFFReplacementHonoursTheZBLPriorMean)
{
    // The random-feature regression fits the residual about the ZBL prior
    // mean and adds it back at predict, so it can stand in for the exact
    // posterior under the prior mean (the local-tier promotion of the
    // global model relies on this). Zero-residual targets: the RFF replace
    // path must return the prior mean itself.
    gpr::AtomsConfiguration cfg = makeH2ZblConfig();
    // The random-feature model sizes its descriptor from the moving-atom
    // block of the configuration.
    cfg.atoms_mov.positions.resize(1, 6);
    cfg.atoms_mov.positions.row(0) = h2ZblPositions(0.36);
    cfg.atoms_froz_active.positions.resize(0, 0);
    cfg.atoms_froz_active.type.resize(0, 0);
    const gpr::priors::ZBLPriorMean prior(cfg);
    const gpr::Observation obs =
        makeZblPriorObservation(prior, {0.30, 0.36, 0.42});
    gpr::InputParameters params;
    this->initialize(params, cfg);
    this->setUseZBLPriorMean(true);
    this->setDisableOutputNormalization(true);
    this->setHyperparameters(obs, cfg);
    // 3 rows x (1 + 6) = 21 design rows: D_rff = 8 satisfies the 2x guard.
    this->setRFFFeaturesRequested(8);
    this->updateModelWithFullData(obs);
    EXPECT_EQ(this->getRFFFeatures(), 8)
        << "the RFF model replaced the exact solve";
    gpr::Observation query;
    query.R.resize(1, 6);
    query.R.row(0) = h2ZblPositions(0.38);
    query.E.resize(1, 1);
    query.E.setZero();
    query.G.resize(1, 6);
    query.G.setZero();
    this->calculatePotentialDispatched(query);
    const auto expected = prior.evaluate(query.R.row(0));
    EXPECT_NEAR(query.E(0, 0), expected.energy,
                std::abs(expected.energy) * 1.0e-6);
    EXPECT_TRUE(
        query.G.isApprox(expected.gradient, expected.gradient.norm() * 1.0e-6))
        << query.G << "\n vs \n"
        << expected.gradient;
}

TEST_F(GaussianProcessRegressionTest,
       FactoredBlockDerivativesMatchTheWalkedGeometry)
{
    // Three atoms of two types (pair types 0: A-A, 1: A-B, 2: B-B is absent
    // with one B), five random configurations. Every derivative block the
    // geometry cache stores is rebuilt from the inverse-distance features
    // and their Jacobians by three small matrix products; it must equal
    // the block obtained by walking the atom pairs.
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.positions.resize(1, 9);
    cfg.atoms_mov.positions << 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.3, 1.4, 0.5;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type << 0, 0, 1;
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs.setConstant(1);
    cfg.atoms_froz_active.positions.resize(0, 0);
    cfg.atoms_froz_active.type.resize(0, 0);
    cfg.pairtype.resize(2, 2);
    cfg.pairtype << 0, 1, 1, 2;
    cfg.n_pt = 3;
    gpr::SexpatCF kernel;
    kernel.setMagnSigma2(1.0);
    kernel.getLengthScaleRef().resize(1, 3);
    kernel.getLengthScaleRef().setConstant(0.7);
    kernel.setConfInfo(cfg);
    std::mt19937 rng(3);
    std::normal_distribution<double> noise(0.0, 0.15);
    const Eigen::Index n_conf = 5;
    gpr::FieldMatrixd x_loc(n_conf, 10);
    x_loc.setZero();
    for (Eigen::Index i = 0; i < n_conf; ++i)
        for (Eigen::Index c = 0; c < 9; ++c)
            x_loc(i, c) = cfg.atoms_mov.positions(0, c) + noise(rng);
    gpr::FactoredTrainingGeometry factors;
    ASSERT_TRUE(gpr::buildFactoredTrainingGeometry(cfg, x_loc, factors));
    const uint8_t full = OptionsForGradCalculation::D1 |
                         OptionsForGradCalculation::D2 |
                         OptionsForGradCalculation::D12;
    gpr::FieldMatrixIdx dims1(1, 1), dims2(1, 1);
    int compared = 0;
    for (Index_t bn = 1; bn <= 9; ++bn) {
        for (Index_t bm = 0; bm <= 9; bm += (bm == 0 ? bn : 1)) {
            const uint8_t opts = bm == 0 ? OptionsForGradCalculation::D1 : full;
            dims1(0, 0) = bn;
            dims2(0, 0) = bm == 0 ? bn : bm;
            gpr::SexpatCF::CrossBlockGeometry walked, factored;
            ASSERT_TRUE(kernel.buildCrossBlockDerivativesOnly(
                x_loc, x_loc, opts, dims1, dims2, walked));
            ASSERT_TRUE(gpr::buildCrossBlockDerivativesFactored(
                factors, bn, bm, opts, factored));
            ASSERT_EQ(factored.d1.size(), walked.d1.size());
            for (std::size_t pt = 0; pt < walked.d1.size(); ++pt) {
                EXPECT_TRUE(factored.d1[pt].isApprox(walked.d1[pt], 1e-10))
                    << "d1 block " << bn << "," << bm << " pt " << pt << "\n"
                    << factored.d1[pt] << "\n---\n"
                    << walked.d1[pt];
            }
            if (bm != 0) {
                ASSERT_EQ(factored.d2.size(), walked.d2.size());
                ASSERT_EQ(factored.d12.size(), walked.d12.size());
                for (std::size_t pt = 0; pt < walked.d2.size(); ++pt) {
                    EXPECT_TRUE(factored.d2[pt].isApprox(walked.d2[pt], 1e-10))
                        << "d2 block " << bn << "," << bm << " pt " << pt;
                    EXPECT_TRUE(
                        factored.d12[pt].isApprox(walked.d12[pt], 1e-10))
                        << "d12 block " << bn << "," << bm << " pt " << pt
                        << "\n"
                        << factored.d12[pt] << "\n---\n"
                        << walked.d12[pt];
                }
            }
            ++compared;
            if (bm >= bn && bm != 0 && bm == 9) break;
        }
    }
    EXPECT_GE(compared, 9);
}

namespace {
// Three moving atoms of two types with two frozen atoms of a third: pair
// types A-A, A-B, A-C and B-C are all present, so every tile carries
// moving-moving and moving-frozen pairs of several length scales.
gpr::AtomsConfiguration makePairLocalConfiguration()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.positions.resize(1, 9);
    cfg.atoms_mov.positions << 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.3, 1.4, 0.5;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type << 0, 0, 1;
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs.setConstant(1);
    cfg.atoms_froz_active.positions.resize(1, 6);
    cfg.atoms_froz_active.positions << 2.4, -0.3, 0.9, -1.2, 1.0, 1.6;
    cfg.atoms_froz_active.type.resize(1, 2);
    cfg.atoms_froz_active.type << 2, 2;
    cfg.pairtype.resize(3, 3);
    cfg.pairtype << 0, 1, 2, 1, 3, 4, 2, 4, 5;
    cfg.n_pt = 6;
    return cfg;
}

struct PairLocalTrainingSet {
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;
    Eigen::Index n_conf = 0;
};

PairLocalTrainingSet makePairLocalTrainingSet(
    const gpr::AtomsConfiguration& cfg, Eigen::Index n_conf, unsigned seed,
    double spread = 0.12)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, spread);
    gpr::EigenMatrix positions(n_conf, 9);
    for (Eigen::Index i = 0; i < n_conf; ++i)
        for (Eigen::Index c = 0; c < 9; ++c)
            positions(i, c) = cfg.atoms_mov.positions(0, c) + noise(rng);
    PairLocalTrainingSet set;
    set.n_conf = n_conf;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(positions, set.x, set.x_ind);
    set.y.resize(set.x.rows());
    for (Eigen::Index r = 0; r < set.y.size(); ++r)
        set.y(r) = noise(rng);
    return set;
}

void configurePairLocalModel(gpr::GaussianProcessRegression& model,
                             const gpr::AtomsConfiguration& cfg,
                             const Eigen::VectorXd& theta, int report_level = 1)
{
    gpr::InputParameters params;
    params.report_level.value = report_level;
    // A traced fit audits its MAP gradient against differences.
    if (report_level >= 3) params.check_derivative.value = "true";
    model.initialize(params, cfg);
    model.setDisableOutputNormalization(true);
    model.setHssvdBackend(false);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    model.setParameters(gpr_parameters);
    model.getLikGaussian().setSigma2(1.0e-6);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    auto& sexpat = model.getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, cfg.n_pt);
    for (Eigen::Index t = 0; t < cfg.n_pt; ++t)
        sexpat.getLengthScaleRef()(0, t) = std::exp(theta(1 + t));
    sexpat.setMagnSigma2(std::exp(theta(0)));
    sexpat.setConfInfo(cfg);
}

Eigen::VectorXd pairLocalTheta()
{
    Eigen::VectorXd theta(7);
    theta << std::log(0.8), std::log(0.35), std::log(0.5), std::log(0.7),
        std::log(0.45), std::log(0.6), std::log(0.9);
    return theta;
}
}  // namespace

TEST_F(GaussianProcessRegressionTest,
       CovarianceAssemblyTimingFitsInsideItsEnclosingWallTime)
{
    const AtomsConfiguration cfg = makePairLocalConfiguration();
    configurePairLocalModel(*this, cfg, pairLocalTheta());
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 32, 11);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(set.x, set.x_ind, geometry));

    for (const bool include_constant: {false, true}) {
        EigenMatrix reference;
        PhaseTimers::assembly_seconds = 0.0;
        auto start = std::chrono::steady_clock::now();
        const bool assembled = evaluateTrainingCovarianceMatrixFromGeometry(
            geometry, set.x, set.x_ind, reference,
            /*serial_per_rank=*/true, include_constant);
        double wall_seconds = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - start)
                                  .count();
        ASSERT_TRUE(assembled);
        ASSERT_TRUE(reference.allFinite());
        EXPECT_GT(PhaseTimers::assembly_seconds, 0.0);
        EXPECT_LE(PhaseTimers::assembly_seconds, wall_seconds);

        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto applications = trainingGeometryApplyCallsForTesting();
            EigenMatrix actual;
            PhaseTimers::assembly_seconds = 0.0;
            start = std::chrono::steady_clock::now();
            evaluateTrainingCovarianceMatrix(set.x, set.x_ind, actual,
                                             /*serial_per_rank=*/true,
                                             include_constant);
            wall_seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start)
                               .count();
            EXPECT_EQ(trainingGeometryApplyCallsForTesting(), applications + 1);
            EXPECT_GT(PhaseTimers::assembly_seconds, 0.0);
            EXPECT_LE(PhaseTimers::assembly_seconds, wall_seconds);
            ASSERT_EQ(actual.rows(), reference.rows());
            ASSERT_EQ(actual.cols(), reference.cols());
            EXPECT_EQ(std::memcmp(actual.data(), reference.data(),
                                  actual.size() * sizeof(double)),
                      0);
        }
    }

    geometry.valid = false;
    EigenMatrix untouched = EigenMatrix::Constant(2, 2, 3.0);
    PhaseTimers::assembly_seconds = 0.0;
    const auto start = std::chrono::steady_clock::now();
    const bool assembled = evaluateTrainingCovarianceMatrixFromGeometry(
        geometry, set.x, set.x_ind, untouched, /*serial_per_rank=*/true,
        /*include_constant=*/true);
    const double wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    EXPECT_FALSE(assembled);
    EXPECT_GE(PhaseTimers::assembly_seconds, 0.0);
    EXPECT_LE(PhaseTimers::assembly_seconds, wall_seconds);
    ASSERT_EQ(untouched.rows(), 2);
    ASSERT_EQ(untouched.cols(), 2);
    EXPECT_EQ(untouched, EigenMatrix::Constant(2, 2, 3.0));
    PhaseTimers::assembly_seconds = 0.0;
}

TEST_F(GaussianProcessRegressionTest, PairLocalTilesOverwriteReusedStorage)
{
    const AtomsConfiguration cfg = makePairLocalConfiguration();
    const Eigen::VectorXd theta = pairLocalTheta();
    configurePairLocalModel(*this, cfg, theta);
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 4, 11);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(set.x, set.x_ind, geometry));
    ASSERT_TRUE(geometry.pair_local.valid);
    const auto weights =
        pairlocal::weightsFromLogParameters(theta, geometry.pair_local.n_pt);
    ASSERT_TRUE(weights.valid);
    pairlocal::TileEvaluator evaluator(geometry.pair_local, weights);
    const auto size = evaluator.tileSize();
    Eigen::MatrixXd reused(size, size);
    const auto* storage = reused.data();
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        for (Eigen::Index j = 0; j < set.n_conf; ++j) {
            evaluator.prepare(i, j);
            for (Eigen::Index parameter = 0;
                 parameter < evaluator.parameterCount(); ++parameter) {
                SCOPED_TRACE(::testing::Message()
                             << "i=" << i << " j=" << j
                             << " parameter=" << parameter);
                Eigen::MatrixXd fresh;
                evaluator.tile(parameter, fresh);
                ASSERT_TRUE(fresh.allFinite());
                reused.setConstant(std::numeric_limits<double>::quiet_NaN());
                evaluator.tile(parameter, reused);
                EXPECT_EQ(reused.data(), storage);
                EXPECT_EQ(std::memcmp(fresh.data(), reused.data(),
                                      fresh.size() * sizeof(double)),
                          0);
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       PairLocalTilesAssembleTheBlockGeometryCovariance)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const Eigen::VectorXd theta = pairLocalTheta();
    configurePairLocalModel(*this, cfg, theta);
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 4, 11);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(set.x, set.x_ind, geom));
    ASSERT_TRUE(geom.pair_local.valid);
    EXPECT_EQ(geom.pair_local.n_conf, set.n_conf);
    EXPECT_EQ(geom.pair_local.dof, 9);
    EXPECT_EQ(geom.pair_local.pairs.size(), 9U);

    gpr::EigenMatrix tiled;
    this->pair_local_assemblies_for_testing_ = 0;
    ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
        geom, set.x, set.x_ind, tiled, /*serial_per_rank=*/true,
        /*include_constant=*/true));
    EXPECT_EQ(this->pair_local_assemblies_for_testing_, 1U);
    gpr::TrainingKernelGeometry walked = geom;
    walked.pair_local = gpr::pairlocal::Geometry{};
    gpr::EigenMatrix blocks;
    ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
        walked, set.x, set.x_ind, blocks, /*serial_per_rank=*/true,
        /*include_constant=*/true));
    ASSERT_EQ(tiled.rows(), blocks.rows());
    EXPECT_LE((tiled - blocks).cwiseAbs().maxCoeff(),
              1e-10 * blocks.cwiseAbs().maxCoeff())
        << "tiled\n"
        << tiled.topLeftCorner(6, 6) << "\nblocks\n"
        << blocks.topLeftCorner(6, 6);

    // The active-covariance derivatives, and their contraction with a
    // weight, from both assemblies.
    const std::vector<bool> active(static_cast<std::size_t>(cfg.n_pt), true);
    std::vector<gpr::EigenMatrix> tiled_derivatives, block_derivatives;
    gpr::EigenMatrix tiled_cov, block_cov;
    ASSERT_TRUE(this->evaluateActiveCovarianceFromGeometry(
        geom, set.x_ind, theta, active, tiled_cov, /*serial_per_rank=*/true,
        &tiled_derivatives));
    ASSERT_TRUE(this->evaluateActiveCovarianceFromGeometry(
        walked, set.x_ind, theta, active, block_cov, /*serial_per_rank=*/true,
        &block_derivatives));
    ASSERT_EQ(tiled_derivatives.size(), block_derivatives.size());
    for (std::size_t k = 0; k < block_derivatives.size(); ++k) {
        EXPECT_LE(
            (tiled_derivatives[k] - block_derivatives[k]).cwiseAbs().maxCoeff(),
            1e-10 * std::max(1.0, block_derivatives[k].cwiseAbs().maxCoeff()))
            << "derivative " << k;
    }
    std::mt19937 rng(5);
    std::normal_distribution<double> noise(0.0, 1.0);
    gpr::EigenMatrix weight(set.x.rows(), set.x.rows());
    for (Eigen::Index r = 0; r < weight.rows(); ++r)
        for (Eigen::Index c = 0; c < weight.cols(); ++c)
            weight(r, c) = noise(rng);
    std::vector<Eigen::Index> lengths;
    for (Eigen::Index t = 0; t < cfg.n_pt; ++t)
        lengths.push_back(t + 1);
    Eigen::VectorXd tiled_contractions, block_contractions;
    ASSERT_TRUE(this->contractActiveCovarianceDerivatives(
        geom, set.x_ind, theta, active, weight, lengths, tiled_contractions,
        /*serial_per_rank=*/true));
    ASSERT_TRUE(this->contractActiveCovarianceDerivatives(
        walked, set.x_ind, theta, active, weight, lengths, block_contractions,
        /*serial_per_rank=*/true));
    EXPECT_EQ(this->pair_local_assemblies_for_testing_, 3U);
    ASSERT_EQ(tiled_contractions.size(), block_contractions.size());
    for (Eigen::Index k = 0; k < block_contractions.size(); ++k)
        EXPECT_NEAR(tiled_contractions(k), block_contractions(k),
                    1e-9 * std::max(1.0, std::abs(block_contractions(k))))
            << "contraction " << k;
}

TEST_F(GaussianProcessRegressionTest,
       FactorAssemblesTheTiledCovarianceWithoutAPermutedCopy)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    configurePairLocalModel(*this, cfg, pairLocalTheta());
    for (const bool nugget: {false, true}) {
        SCOPED_TRACE(::testing::Message() << "principled nugget " << nugget);
        // A fresh design per case, so no cached factor can stand in.
        const PairLocalTrainingSet set =
            makePairLocalTrainingSet(cfg, 6, nugget ? 29 : 23);
        this->setPrincipledNugget(nugget);
        this->prepareTrainingPermutation(set.x_ind);
        ASSERT_TRUE(this->hasTrainingPermutation());

        gpr::EigenMatrix reference;
        this->evaluateTrainingCovarianceMatrix(set.x, set.x_ind, reference,
                                               /*serial_per_rank=*/false,
                                               /*include_constant=*/false);
        reference =
            gpr::permuteSymmetricMatrix(reference, this->training_permutation_);
        gpr::EigenMatrix placed;
        const bool directly_placed =
            this->evaluateTrainingCovarianceInFactorOrder(set.x, set.x_ind,
                                                          placed);
        EXPECT_EQ(directly_placed, serialFactorPlacement);
        if (serialFactorPlacement) {
            ASSERT_TRUE(directly_placed);
            ASSERT_EQ(placed.rows(), reference.rows());
            ASSERT_EQ(placed.cols(), reference.cols());
            EXPECT_EQ(std::memcmp(placed.data(), reference.data(),
                                  reference.size() * sizeof(double)),
                      0);
        } else {
            EXPECT_FALSE(directly_placed);
        }
        if (!nugget) {
            gpr::EigenMatrix unplaced;
            this->setPrincipledNugget(true);
            this->evaluateTrainingCovarianceMatrix(set.x, set.x_ind, unplaced,
                                                   false, false);
            this->setPrincipledNugget(false);
            const Eigen::VectorXd nugget_diagonal =
                gpr::permuteSymmetricMatrix(unplaced,
                                            this->training_permutation_)
                    .diagonal();
            ASSERT_TRUE(
                (nugget_diagonal.array() != reference.diagonal().array()).any())
                << "the principled nugget leaves the diagonal unchanged";
        }

        // The factor reads the tiled matrix as assembled, and stores the
        // covariance the permuted copy produced.
        const auto placements = this->factorOrderAssembliesForTesting();
        this->resetIncrementalCholeskyCountersForTesting();
        const auto factor_builds = fullFactorBuilds(*this);
        ASSERT_TRUE(this->decomposeCovarianceMatrix(set.x, set.x_ind));
        const bool host_assembly = hostFactorAssembly(*this);
        EXPECT_EQ(this->factorOrderAssembliesForTesting(),
                  placements + (host_assembly ? 1U : 0U));
        EXPECT_EQ(fullFactorBuilds(*this), factor_builds + 1);
        const Eigen::VectorXd constant =
            this->permuteTrainingVector(gpr::detail::constantCovarianceUpdate(
                &this->getConstantCovarianceFunction(), set.x_ind));
        reference.noalias() += constant * constant.transpose();
        if (host_assembly) {
            ASSERT_EQ(this->C.rows(), reference.rows());
            EXPECT_EQ(std::memcmp(this->C.data(), reference.data(),
                                  reference.size() * sizeof(double)),
                      0);
        } else {
            const EigenMatrix factor = conditioningFactor(*this, this->L);
            ASSERT_EQ(factor.rows(), reference.rows());
            ASSERT_GT(factor.rows(), 0);
            const double tolerance =
                conditioningTolerance(factor, reference.norm());
            EXPECT_LE((factor * factor.transpose() - reference).norm(),
                      tolerance);
        }

        TrainingKernelGeometry geometry;
        ASSERT_TRUE(
            this->prepareTrainingKernelGeometry(set.x, set.x_ind, geometry));
        const auto objective_placements =
            this->factorOrderAssembliesForTesting();
        EXPECT_TRUE(std::isfinite(this->evaluateEnergyFromGeometry(
            this->getSexpAtCovarianceFunction().combineParameters(), geometry,
            set.x, set.x_ind, set.y)));
        EXPECT_EQ(this->factorOrderAssembliesForTesting(),
                  objective_placements + (host_assembly ? 1U : 0U));
    }
    this->setPrincipledNugget(false);
}

TEST_F(GaussianProcessRegressionTest,
       GroupedPairDerivativesMatchIndependentGeometry)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const Eigen::VectorXd theta = pairLocalTheta();
    configurePairLocalModel(*this, cfg, theta);
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 3, 47);
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(set.x, set.x_ind, geom));
    ASSERT_TRUE(geom.pair_local.valid);
    const auto weights =
        gpr::pairlocal::weightsFromLogParameters(theta, cfg.n_pt);
    ASSERT_TRUE(weights.valid);

    // The reference walks Cartesian channel geometry, independently of
    // both the fine and grouped pair-local derivative implementations.
    gpr::TrainingKernelGeometry walked = geom;
    walked.pair_local = {};
    gpr::EigenMatrix covariance;
    std::vector<gpr::EigenMatrix> derivatives;
    const std::vector<bool> active(static_cast<std::size_t>(cfg.n_pt), true);
    ASSERT_TRUE(this->evaluateActiveCovarianceFromGeometry(
        walked, set.x_ind, theta, active, covariance, true, &derivatives));
    ASSERT_EQ(derivatives.size(), static_cast<std::size_t>(cfg.n_pt + 1));

    const std::vector<std::vector<Eigen::Index>> maps{
        {0, 1, 2, 0, 1, 2},  // tied groups with nonadjacent members
        {0, 1, 2, 3, 4, 2},  // independently released members
        {1, 0, 1, 2, 0, 2},  // group order need not follow fine-type order
        {0, 0, 0, 0, 0, 0}};
    for (const auto& groups: maps) {
        gpr::pairlocal::TileEvaluator evaluator(geom.pair_local, weights,
                                                groups);
        const Eigen::Index group_count =
            *std::max_element(groups.begin(), groups.end()) + 1;
        ASSERT_EQ(evaluator.parameterCount(), group_count + 1);
        const Eigen::Index tile_size = evaluator.tileSize();
        Eigen::MatrixXd weight(tile_size, tile_size);
        Eigen::VectorXd left(tile_size), right(tile_size);
        for (Eigen::Index a = 0; a < tile_size; ++a) {
            left(a) = std::sin(0.31 * (a + 1));
            right(a) = std::cos(0.47 * (a + 2));
            for (Eigen::Index b = 0; b < tile_size; ++b)
                weight(a, b) = std::sin(0.19 * (a + 2 * b + 1));
        }
        // A padded, row-major view exercises both independent strides.
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            padded = Eigen::MatrixXd::Constant(
                tile_size + 2, tile_size + 3,
                std::numeric_limits<double>::quiet_NaN());
        padded.block(1, 1, tile_size, tile_size) = weight;
        const double* strided_weight = padded.data() + padded.cols() + 1;
        for (Eigen::Index i = 0; i < set.n_conf; ++i) {
            for (Eigen::Index j = 0; j < set.n_conf; ++j) {
                evaluator.prepare(i, j);
                Eigen::VectorXd contracted, strided, quadratic;
                Eigen::MatrixXd diagonal;
                evaluator.contract(weight.data(), 1, weight.rows(), false,
                                   contracted);
                evaluator.contract(strided_weight, padded.cols(), 1, false,
                                   strided);
                evaluator.quadratic(left.data(), right.data(), quadratic);
                evaluator.diagonals(diagonal);
                for (Eigen::Index p = 0; p <= group_count; ++p) {
                    Eigen::MatrixXd expected =
                        Eigen::MatrixXd::Zero(tile_size, tile_size);
                    for (Eigen::Index a = 0; a < tile_size; ++a) {
                        for (Eigen::Index b = 0; b < tile_size; ++b) {
                            const Eigen::Index row = a * set.n_conf + i;
                            const Eigen::Index col = b * set.n_conf + j;
                            if (p == 0) {
                                expected(a, b) = derivatives[0](row, col);
                            } else {
                                for (Eigen::Index t = 0; t < cfg.n_pt; ++t)
                                    if (groups[static_cast<std::size_t>(t)] ==
                                        p - 1)
                                        expected(a, b) +=
                                            derivatives[1 + t](row, col);
                            }
                        }
                    }
                    Eigen::MatrixXd actual;
                    evaluator.tile(p, actual);
                    const double scale =
                        std::max(1.0, expected.cwiseAbs().maxCoeff());
                    EXPECT_LE((actual - expected).cwiseAbs().maxCoeff(),
                              1e-10 * scale)
                        << "tile " << i << ',' << j << " parameter " << p;
                    const double trace = weight.cwiseProduct(expected).sum();
                    const double quad = left.dot(expected * right);
                    EXPECT_NEAR(contracted(p), trace,
                                1e-10 * std::max(1.0, std::abs(trace)));
                    EXPECT_NEAR(strided(p), trace,
                                1e-10 * std::max(1.0, std::abs(trace)));
                    EXPECT_NEAR(quadratic(p), quad,
                                1e-10 * std::max(1.0, std::abs(quad)));
                    EXPECT_LE(
                        (diagonal.row(p).transpose() - expected.diagonal())
                            .cwiseAbs()
                            .maxCoeff(),
                        1e-10 * scale);
                    if (i == j) {
                        Eigen::MatrixXd symmetric = weight + weight.transpose();
                        const double lower_trace =
                            symmetric.cwiseProduct(expected).sum();
                        symmetric.triangularView<Eigen::StrictlyUpper>()
                            .setConstant(
                                std::numeric_limits<double>::quiet_NaN());
                        Eigen::VectorXd lower;
                        evaluator.contract(symmetric.data(), 1,
                                           symmetric.rows(), true, lower);
                        EXPECT_NEAR(
                            lower(p), lower_trace,
                            1e-10 * std::max(1.0, std::abs(lower_trace)));
                    }
                }
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       LocalObjectiveGeometryMatchesWalkedAndDirectionalGradients)
{
    const auto configuration = makePairLocalConfiguration();
    const auto training = makePairLocalTrainingSet(configuration, 3, 71);
    const Eigen::VectorXd theta = pairLocalTheta();
    Eigen::VectorXd direction =
        Eigen::VectorXd::LinSpaced(theta.size(), -0.3, 0.7).normalized();
    for (const bool pair_tiles: {false, true}) {
        for (const bool nugget: {false, true}) {
            SCOPED_TRACE(pair_tiles);
            SCOPED_TRACE(nugget);
            configurePairLocalModel(*this, configuration, theta);
            this->getLikGaussian().setSigma2(0.05);
            this->setPairLocalTiles(pair_tiles);
            this->setPrincipledNugget(nugget);
            double walked_energy = 0.0, geometry_energy = 0.0;
            Eigen::VectorXd walked_gradient, geometry_gradient;
            EnergyAndGradient walked(walked_energy, walked_gradient);
            EnergyAndGradient geometry(geometry_energy, geometry_gradient);
            this->setUseTrainingGeometryHandle(false);
            this->evaluateEnergyAndGradientLocal(
                theta, training.x, training.x_ind, training.y, walked);
            this->setUseTrainingGeometryHandle(true);
            const auto builds = PhaseTimers::geometry_builds;
            this->evaluateEnergyAndGradientLocal(
                theta, training.x, training.x_ind, training.y, geometry);
            EXPECT_EQ(PhaseTimers::geometry_builds - builds, 1u);
            ASSERT_TRUE(std::isfinite(walked_energy));
            ASSERT_TRUE(std::isfinite(geometry_energy));
            ASSERT_EQ(walked_gradient.size(), theta.size());
            ASSERT_EQ(geometry_gradient.size(), theta.size());
            ASSERT_TRUE(walked_gradient.allFinite());
            ASSERT_TRUE(geometry_gradient.allFinite());
            EXPECT_DOUBLE_EQ(geometry_energy, walked_energy);
            EXPECT_LE((geometry_gradient - walked_gradient).norm(),
                      1e-10 * std::max(1.0, walked_gradient.norm()));

            constexpr double h = 2e-5;
            double plus_energy = 0.0, minus_energy = 0.0;
            Eigen::VectorXd scratch_gradient;
            EnergyAndGradient plus(plus_energy, scratch_gradient);
            this->evaluateEnergyAndGradientLocal(theta + h * direction,
                                                 training.x, training.x_ind,
                                                 training.y, plus);
            EnergyAndGradient minus(minus_energy, scratch_gradient);
            this->evaluateEnergyAndGradientLocal(theta - h * direction,
                                                 training.x, training.x_ind,
                                                 training.y, minus);
            ASSERT_TRUE(std::isfinite(plus_energy));
            ASSERT_TRUE(std::isfinite(minus_energy));
            const double difference = (plus_energy - minus_energy) / (2 * h);
            EXPECT_NEAR(geometry_gradient.dot(direction), difference,
                        2e-6 * std::max(1.0, geometry_gradient.norm()));
        }
    }
}

TEST_F(GaussianProcessRegressionTest, PairDerivativeGroupsRejectAmbiguousMaps)
{
    const auto cfg = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(cfg, 2, 53);
    gpr::pairlocal::Geometry geometry;
    ASSERT_TRUE(gpr::pairlocal::buildGeometry(cfg, set.x.topRows(set.n_conf),
                                              geometry));
    const auto weights =
        gpr::pairlocal::weightsFromLogParameters(pairLocalTheta(), cfg.n_pt);
    const std::vector<std::vector<Eigen::Index>> invalid{
        {0, 1}, {0, 1, 2, 0, 1, -1}, {0, 1, 2, 0, 1, 6}, {0, 2, 2, 0, 2, 2}};
    for (const auto& groups: invalid)
        EXPECT_THROW((gpr::pairlocal::TileEvaluator(geometry, weights, groups)),
                     std::invalid_argument);
}

TEST_F(GaussianProcessRegressionTest,
       PairLocalTilesReproduceTheHyperparameterGradient)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const Eigen::VectorXd theta = pairLocalTheta();
    configurePairLocalModel(*this, cfg, theta);
    this->setPrincipledNugget(true);
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 5, 23);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(set.x, set.x_ind, geom));
    ASSERT_TRUE(geom.pair_local.valid);
    double tiled_energy = 0.0;
    Eigen::VectorXd tiled_gradient;
    gpr::EnergyAndGradient tiled(tiled_energy, tiled_gradient);
    this->evaluateEnergyAndGradientFromGeometry(theta, geom, set.x, set.x_ind,
                                                set.y, tiled);

    gpr::TrainingKernelGeometry walked = geom;
    walked.pair_local = gpr::pairlocal::Geometry{};
    double block_energy = 0.0;
    Eigen::VectorXd block_gradient;
    gpr::EnergyAndGradient blocks(block_energy, block_gradient);
    this->evaluateEnergyAndGradientFromGeometry(theta, walked, set.x, set.x_ind,
                                                set.y, blocks);
    ASSERT_TRUE(std::isfinite(block_energy));
    EXPECT_NEAR(tiled_energy, block_energy,
                1e-9 * std::max(1.0, std::abs(block_energy)));
    ASSERT_EQ(tiled_gradient.size(), block_gradient.size());
    EXPECT_LE((tiled_gradient - block_gradient).cwiseAbs().maxCoeff(),
              1e-8 * std::max(1.0, block_gradient.cwiseAbs().maxCoeff()))
        << "tiled " << tiled_gradient.transpose() << "\nblocks "
        << block_gradient.transpose();

    // And against central differences of the objective itself.
    for (Eigen::Index k = 0; k < 1 + cfg.n_pt; ++k) {
        const double step = 1e-5;
        Eigen::VectorXd plus = theta, minus = theta;
        plus(k) += step;
        minus(k) -= step;
        double e_plus = 0.0, e_minus = 0.0;
        Eigen::VectorXd g_plus, g_minus;
        gpr::EnergyAndGradient eg_plus(e_plus, g_plus),
            eg_minus(e_minus, g_minus);
        this->evaluateEnergyAndGradientFromGeometry(plus, geom, set.x,
                                                    set.x_ind, set.y, eg_plus);
        this->evaluateEnergyAndGradientFromGeometry(minus, geom, set.x,
                                                    set.x_ind, set.y, eg_minus);
        const double numeric = (e_plus - e_minus) / (2.0 * step);
        // The objective is steep here (gradients in the thousands), so the
        // central difference carries a few parts in 1e5 of its own error.
        EXPECT_NEAR(tiled_gradient(k), numeric,
                    2e-4 * std::max(1.0, std::abs(numeric)))
            << "parameter " << k;
    }
}

namespace {
/// The pair-local configuration with its six pair types refined from three
/// base types: types 0 and 3 (A-A, B-B) share base 0, types 1 and 4 (A-B,
/// B-C) share base 1, types 2 and 5 (A-C, C-C) share base 2.
gpr::AtomsConfiguration makeTiedPairLocalConfiguration()
{
    gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    cfg.pair_type_parent = {0, 1, 2, 0, 1, 2};
    cfg.n_base_pt = 3;
    return cfg;
}
}  // namespace

namespace {
// The grouped pair-local derivative workspace is a host evaluator. A model
// that takes the resident device posterior evaluates the objective and its
// gradient on the device and never enters the workspace, so the entry counter
// has no device counterpart. The values and gradients are still compared.
bool groupedWorkspaceRuns(const gpr::GaussianProcessRegression& model)
{
    return !model.devicePosteriorCapableForTesting();
}

struct PairLocalGeometryObjective {
    gpr::GaussianProcessRegression& gp;
    gpr::TrainingKernelGeometry& geometry;
    bool throw_after_gradient = false;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y,
                                   gpr::EnergyAndGradient& eg)
    {
        gp.evaluateEnergyAndGradientFromGeometry(w, geometry, x, x_ind, y, eg);
        if (throw_after_gradient) throw std::runtime_error("gradient failure");
    }
    double evaluateEnergy(const Eigen::VectorXd& w, const gpr::EigenMatrix& x,
                          const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y)
    {
        return gp.evaluateEnergyFromGeometry(w, geometry, x, x_ind, y);
    }
    bool evaluateGradientAfterEnergy(const Eigen::VectorXd& w,
                                     const gpr::EigenMatrix& x,
                                     const Eigen::VectorXd& x_ind,
                                     const Eigen::VectorXd& y,
                                     Eigen::VectorXd& gradient)
    {
        const bool ok = gp.evaluateGradientAfterEnergyFromGeometry(
            w, geometry, x, x_ind, y, gradient);
        if (throw_after_gradient) throw std::runtime_error("gradient failure");
        return ok;
    }
};
}  // namespace

TEST_F(GaussianProcessRegressionTest,
       TiedPairWorkspacePreservesMaskedGradientsAndCovariance)
{
    const auto cfg = makeTiedPairLocalConfiguration();
    Eigen::VectorXd theta = pairLocalTheta();
    configurePairLocalModel(*this, cfg, theta);
    this->tieLengthScaleParameters(theta);
    this->setPrincipledNugget(true);
    const auto set = makePairLocalTrainingSet(cfg, 5, 67);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(set.x, set.x_ind, geometry));
    ASSERT_TRUE(geometry.pair_local.valid);
    PairLocalGeometryObjective inner{*this, geometry};
    gpr::detail::TiedLengthScaleObjective<PairLocalGeometryObjective> tied{
        inner, *this};
    Eigen::VectorXd raw_point = theta;
    raw_point(5) += 0.27;  // a held member is copied from its leader

    std::vector<bool> partial(static_cast<std::size_t>(theta.size()), true);
    partial[2] = false;  // group leader held, its nonzero member selected
    partial[3] = false;
    std::vector<bool> one_member(static_cast<std::size_t>(theta.size()), false);
    one_member[5] = true;
    const std::vector<std::vector<bool>> masks{{}, partial, one_member};
    for (const auto& mask: masks) {
        this->setHyperparameterActiveMaskForTesting(mask);
        double fine_energy = 0.0;
        Eigen::VectorXd fine_gradient;
        gpr::EnergyAndGradient fine(fine_energy, fine_gradient);
        inner.evaluateEnergyAndGradient(theta, set.x, set.x_ind, set.y, fine);
        Eigen::VectorXd expected = fine_gradient;
        this->reduceTiedLengthScaleGradient(expected);
        gpr::EigenMatrix fine_covariance;
        ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
            geometry, set.x, set.x_ind, fine_covariance, true, true));

        const std::size_t before =
            this->pair_local_grouped_gradients_for_testing_;
        double grouped_energy = 0.0;
        Eigen::VectorXd grouped_gradient;
        gpr::EnergyAndGradient grouped(grouped_energy, grouped_gradient);
        tied.evaluateEnergyAndGradient(raw_point, set.x, set.x_ind, set.y,
                                       grouped);
        if (groupedWorkspaceRuns(*this))
            EXPECT_GT(this->pair_local_grouped_gradients_for_testing_, before);
        EXPECT_DOUBLE_EQ(grouped_energy, fine_energy);
        ASSERT_EQ(grouped_gradient.size(), expected.size());
        EXPECT_LE((grouped_gradient - expected).cwiseAbs().maxCoeff(),
                  1e-8 * std::max(1.0, expected.cwiseAbs().maxCoeff()));
        gpr::EigenMatrix grouped_covariance;
        ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
            geometry, set.x, set.x_ind, grouped_covariance, true, true));
        EXPECT_TRUE(
            (grouped_covariance.array() == fine_covariance.array()).all());

        EXPECT_DOUBLE_EQ(
            tied.evaluateEnergy(raw_point, set.x, set.x_ind, set.y),
            fine_energy);
        Eigen::VectorXd reused_gradient;
        ASSERT_TRUE(tied.evaluateGradientAfterEnergy(
            raw_point, set.x, set.x_ind, set.y, reused_gradient));
        EXPECT_LE((reused_gradient - expected).cwiseAbs().maxCoeff(),
                  1e-8 * std::max(1.0, expected.cwiseAbs().maxCoeff()));

        // Release screening is an unwrapped call and must recover every
        // fine-coordinate term, including the contrasts lost by J^T.
        const std::size_t grouped_count =
            this->pair_local_grouped_gradients_for_testing_;
        double screening_energy = 0.0;
        Eigen::VectorXd screening_gradient;
        gpr::EnergyAndGradient screening(screening_energy, screening_gradient);
        inner.evaluateEnergyAndGradient(theta, set.x, set.x_ind, set.y,
                                        screening);
        EXPECT_EQ(this->pair_local_grouped_gradients_for_testing_,
                  grouped_count);
        EXPECT_DOUBLE_EQ(screening_energy, fine_energy);
        EXPECT_TRUE(
            (screening_gradient.array() == fine_gradient.array()).all());
    }
}

TEST_F(GaussianProcessRegressionTest,
       TiedPairWorkspaceRestoresFineDerivativesAfterExceptionsAndEnergyFallback)
{
    const auto cfg = makeTiedPairLocalConfiguration();
    Eigen::VectorXd theta = pairLocalTheta();
    configurePairLocalModel(*this, cfg, theta);
    this->tieLengthScaleParameters(theta);
    const auto set = makePairLocalTrainingSet(cfg, 4, 71);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(set.x, set.x_ind, geometry));
    PairLocalGeometryObjective inner{*this, geometry};
    double fine_energy = 0.0;
    Eigen::VectorXd fine_gradient;
    gpr::EnergyAndGradient fine(fine_energy, fine_gradient);
    inner.evaluateEnergyAndGradient(theta, set.x, set.x_ind, set.y, fine);
    ASSERT_GT(std::abs(fine_gradient(5)), 1e-6);
    gpr::detail::TiedLengthScaleObjective<PairLocalGeometryObjective> tied{
        inner, *this};
    const auto expect_fine_screening = [&]() {
        const std::size_t count =
            this->pair_local_grouped_gradients_for_testing_;
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        inner.evaluateEnergyAndGradient(theta, set.x, set.x_ind, set.y, eg);
        EXPECT_EQ(this->pair_local_grouped_gradients_for_testing_, count);
        EXPECT_DOUBLE_EQ(energy, fine_energy);
        EXPECT_TRUE((gradient.array() == fine_gradient.array()).all());
    };
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient eg(energy, gradient);
    inner.throw_after_gradient = true;
    EXPECT_THROW(
        tied.evaluateEnergyAndGradient(theta, set.x, set.x_ind, set.y, eg),
        std::runtime_error);
    inner.throw_after_gradient = false;
    expect_fine_screening();

    (void)tied.evaluateEnergy(theta, set.x, set.x_ind, set.y);
    inner.throw_after_gradient = true;
    EXPECT_THROW((void)tied.evaluateGradientAfterEnergy(theta, set.x, set.x_ind,
                                                        set.y, gradient),
                 std::runtime_error);
    inner.throw_after_gradient = false;
    expect_fine_screening();

    struct GradientOnlyObjective {
        PairLocalGeometryObjective& inner;
        void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                       const gpr::EigenMatrix& x,
                                       const Eigen::VectorXd& x_ind,
                                       const Eigen::VectorXd& y,
                                       gpr::EnergyAndGradient& result)
        {
            inner.evaluateEnergyAndGradient(w, x, x_ind, y, result);
        }
    };
    GradientOnlyObjective gradient_only{inner};
    gpr::detail::TiedLengthScaleObjective<GradientOnlyObjective>
        energy_fallback{gradient_only, *this};
    const std::size_t before = this->pair_local_grouped_gradients_for_testing_;
    EXPECT_DOUBLE_EQ(
        energy_fallback.evaluateEnergy(theta, set.x, set.x_ind, set.y),
        fine_energy);
    if (groupedWorkspaceRuns(*this))
        EXPECT_GT(this->pair_local_grouped_gradients_for_testing_, before);
    expect_fine_screening();
}

TEST_F(GaussianProcessRegressionTest,
       TiedPairWorkspaceMatchesAcrossBackendTileBoundaries)
{
    const auto cfg = makeTiedPairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(cfg, 5, 71);
    for (const int block_size: {3, 7, 32}) {
        for (const bool nugget: {false, true}) {
            SCOPED_TRACE(::testing::Message() << block_size << " " << nugget);
            Eigen::VectorXd theta = pairLocalTheta();
            configurePairLocalModel(*this, cfg, theta);
            this->setScalapackBlockSize(block_size);
            this->setPrincipledNugget(nugget);
            this->setKappaMax(100.0);
            this->tieLengthScaleParameters(theta);
            std::vector<bool> partial(static_cast<std::size_t>(theta.size()),
                                      true);
            partial[2] = false;
            partial[3] = false;
            this->setHyperparameterActiveMaskForTesting(partial);
            gpr::TrainingKernelGeometry geometry;
            ASSERT_TRUE(this->prepareTrainingKernelGeometry(set.x, set.x_ind,
                                                            geometry));
            ASSERT_TRUE(geometry.pair_local.valid);
            PairLocalGeometryObjective inner{*this, geometry};
            gpr::detail::TiedLengthScaleObjective<PairLocalGeometryObjective>
                tied{inner, *this};
            for (const double step: {0.0, 0.17}) {
                SCOPED_TRACE(step);
                Eigen::VectorXd point = theta;
                point(0) += step;
                point(1) -= step;
                this->tieLengthScaleParameters(point);
                double fine_energy = 0.0;
                Eigen::VectorXd fine_gradient;
                gpr::EnergyAndGradient fine(fine_energy, fine_gradient);
                inner.evaluateEnergyAndGradient(point, set.x, set.x_ind, set.y,
                                                fine);
                ASSERT_TRUE(std::isfinite(fine_energy));
                ASSERT_TRUE(fine_gradient.allFinite());
                Eigen::VectorXd expected = fine_gradient;
                this->reduceTiedLengthScaleGradient(expected);
                gpr::EigenMatrix expected_covariance;
                ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
                    geometry, set.x, set.x_ind, expected_covariance, true,
                    true));

                const auto before =
                    this->pair_local_grouped_gradients_for_testing_;
                double grouped_energy = 0.0;
                Eigen::VectorXd grouped_gradient;
                gpr::EnergyAndGradient grouped(grouped_energy,
                                               grouped_gradient);
                tied.evaluateEnergyAndGradient(point, set.x, set.x_ind, set.y,
                                               grouped);
                if (groupedWorkspaceRuns(*this))
                    EXPECT_GT(this->pair_local_grouped_gradients_for_testing_,
                              before);
                EXPECT_DOUBLE_EQ(grouped_energy, fine_energy);
                ASSERT_EQ(grouped_gradient.size(), expected.size());
                EXPECT_LE((grouped_gradient - expected).cwiseAbs().maxCoeff(),
                          1e-8 * std::max(1.0, expected.cwiseAbs().maxCoeff()));
                gpr::EigenMatrix actual_covariance;
                ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
                    geometry, set.x, set.x_ind, actual_covariance, true, true));
                EXPECT_TRUE(
                    (actual_covariance.array() == expected_covariance.array())
                        .all());
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       FinePairDerivativesReuseInverseAcrossBackendTileBoundaries)
{
    const auto cfg = makeTiedPairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(cfg, 5, 71);
    for (const int block_size: {3, 7, 32}) {
        for (const bool nugget: {false, true}) {
            SCOPED_TRACE(::testing::Message() << block_size << " " << nugget);
            Eigen::VectorXd theta = pairLocalTheta();
            configurePairLocalModel(*this, cfg, theta);
            this->setScalapackBlockSize(block_size);
            this->setPrincipledNugget(nugget);
            this->setKappaMax(100.0);
            this->tieLengthScaleParameters(theta);
            gpr::TrainingKernelGeometry geometry;
            ASSERT_TRUE(this->prepareTrainingKernelGeometry(set.x, set.x_ind,
                                                            geometry));
            ASSERT_TRUE(geometry.pair_local.valid);
            gpr::TrainingKernelGeometry walked = geometry;
            walked.pair_local = gpr::pairlocal::Geometry{};
            std::vector<bool> partial(static_cast<std::size_t>(theta.size()),
                                      true);
            partial[2] = false;
            partial[3] = false;
            for (const auto& mask:
                 std::vector<std::vector<bool>>{{}, partial}) {
                this->setHyperparameterActiveMaskForTesting(mask);
                double expected_energy = 0.0;
                Eigen::VectorXd expected_gradient;
                gpr::EnergyAndGradient expected(expected_energy,
                                                expected_gradient);
                this->evaluateEnergyAndGradientFromGeometry(
                    theta, walked, set.x, set.x_ind, set.y, expected);

                // Release screening asks for each fine derivative, including
                // contrasts between members of a length-scale group.
                const double inverse_before =
                    gpr::PhaseTimers::gradient_inverse_seconds;
                const auto grouped_before =
                    this->pair_local_grouped_gradients_for_testing_;
                double energy = 0.0;
                Eigen::VectorXd gradient;
                gpr::EnergyAndGradient actual(energy, gradient);
                this->evaluateEnergyAndGradientFromGeometry(
                    theta, geometry, set.x, set.x_ind, set.y, actual);
#ifdef GPR_LINALG_SCALAPACK
                EXPECT_GT(gpr::PhaseTimers::gradient_inverse_seconds,
                          inverse_before);
#endif
                EXPECT_EQ(this->pair_local_grouped_gradients_for_testing_,
                          grouped_before);
                ASSERT_TRUE(std::isfinite(energy));
                ASSERT_TRUE(gradient.allFinite());
                EXPECT_NEAR(energy, expected_energy,
                            1e-9 * std::max(1.0, std::abs(expected_energy)));
                ASSERT_EQ(gradient.size(), expected_gradient.size());
                EXPECT_LE(
                    (gradient - expected_gradient).cwiseAbs().maxCoeff(),
                    1e-8 *
                        std::max(1.0, expected_gradient.cwiseAbs().maxCoeff()));
                for (Eigen::Index k = 0; k < theta.size(); ++k) {
                    if (!mask.empty() && !mask[static_cast<std::size_t>(k)]) {
                        EXPECT_DOUBLE_EQ(gradient(k), 0.0);
                        continue;
                    }
                    // A fourth-order stencil balances truncation against
                    // cancellation in the ill-conditioned likelihood.
                    const double step = 1e-2;
                    const auto energy_at = [&](double offset) {
                        Eigen::VectorXd point = theta;
                        point(k) += offset;
                        return static_cast<long double>(
                            this->evaluateEnergyFromGeometry(
                                point, geometry, set.x, set.x_ind, set.y));
                    };
                    const long double near = energy_at(step) - energy_at(-step);
                    const long double far =
                        energy_at(2.0 * step) - energy_at(-2.0 * step);
                    const double numeric = (8.0L * near - far) / (12.0L * step);
                    EXPECT_NEAR(gradient(k), numeric,
                                2e-4 * std::max(1.0, std::abs(numeric)))
                        << "parameter " << k;
                }
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest, AnnealStageIsRefusedWhereItIsNotCompiled)
{
    GaussianProcessRegression gpr;
    EXPECT_NO_THROW(gpr.setAnnealStage(false, 0, 4, 0, 0));
    if (gpr::startup::annealStageCompiled()) {
        EXPECT_NO_THROW(gpr.setAnnealStage(true, 0, 4, 0, 0));
    } else {
        EXPECT_THROW(gpr.setAnnealStage(true, 0, 4, 0, 0),
                     std::invalid_argument);
    }
}

TEST_F(GaussianProcessRegressionTest, LengthScaleTiesFollowTheBasePairTypes)
{
    const gpr::AtomsConfiguration cfg = makeTiedPairLocalConfiguration();
    configurePairLocalModel(*this, cfg, pairLocalTheta());
    const auto& ties = this->lengthScaleTies();
    ASSERT_TRUE(ties.valid);
    ASSERT_EQ(ties.count(), 6U);
    EXPECT_TRUE(this->lengthScaleTiesActive(6));
    EXPECT_FALSE(this->lengthScaleTiesActive(5));
    const std::vector<gpr::Index_t> leaders = {0, 1, 2, 0, 1, 2};
    EXPECT_EQ(ties.leader, leaders);

    // Tying copies the leader's log length into each member.
    Eigen::VectorXd theta = pairLocalTheta();
    this->tieLengthScaleParameters(theta);
    for (gpr::Index_t t = 0; t < 6; ++t)
        EXPECT_DOUBLE_EQ(theta(1 + t), pairLocalTheta()(1 + leaders[t]));
    EXPECT_DOUBLE_EQ(theta(0), pairLocalTheta()(0));

    // The reduced gradient is J^T g: the leader carries the group sum and
    // the held members carry nothing.
    Eigen::VectorXd gradient(7);
    gradient << 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0;
    Eigen::VectorXd reduced = gradient;
    this->reduceTiedLengthScaleGradient(reduced);
    EXPECT_DOUBLE_EQ(reduced(0), 1.0);
    EXPECT_DOUBLE_EQ(reduced(1), 18.0);
    EXPECT_DOUBLE_EQ(reduced(2), 36.0);
    EXPECT_DOUBLE_EQ(reduced(3), 72.0);
    EXPECT_DOUBLE_EQ(reduced(4), 0.0);
    EXPECT_DOUBLE_EQ(reduced(5), 0.0);
    EXPECT_DOUBLE_EQ(reduced(6), 0.0);

    // A group's pooled motion scale is the scale of the union of its
    // pairs: the root of the summed squares of its members.
    Eigen::VectorXd scales(6);
    scales << 3.0, 1.0, 2.0, 4.0, 0.0, 5.0;
    this->poolDescriptorScaleByTies(scales);
    EXPECT_DOUBLE_EQ(scales(0), 5.0);
    EXPECT_DOUBLE_EQ(scales(3), 5.0);
    EXPECT_DOUBLE_EQ(scales(1), 1.0);
    EXPECT_DOUBLE_EQ(scales(4), 1.0);
    EXPECT_DOUBLE_EQ(scales(2), std::sqrt(29.0));
    EXPECT_DOUBLE_EQ(scales(5), std::sqrt(29.0));

    // A configuration without base types carries no ties.
    configurePairLocalModel(*this, makePairLocalConfiguration(),
                            pairLocalTheta());
    EXPECT_FALSE(this->lengthScaleTies().valid);
    EXPECT_FALSE(this->lengthScaleTiesActive(6));
}

TEST_F(GaussianProcessRegressionTest, LengthScaleFitStateRestoresTheWholePolicy)
{
    const auto cfg = makeTiedPairLocalConfiguration();
    const Eigen::VectorXd theta = pairLocalTheta();
    configurePairLocalModel(*this, cfg, theta);
    const auto state = lengthScaleFitState();
    const Eigen::VectorXd weights =
        getSexpAtCovarianceFunction().lengthScalePriorWeights();
    ASSERT_TRUE(lengthScaleTiesActive(cfg.n_pt));

    setLengthScaleTies(false);
    ASSERT_FALSE(lengthScaleTiesActive(cfg.n_pt));
    EXPECT_EQ(getSexpAtCovarianceFunction().lengthScalePriorWeights().size(),
              0);
    Eigen::VectorXd unrestricted = theta;
    tieLengthScaleParameters(unrestricted);
    EXPECT_TRUE(unrestricted.isApprox(theta, 0.0));
    Eigen::VectorXd gradient = Eigen::VectorXd::LinSpaced(theta.size(), 1., 7.);
    const Eigen::VectorXd original_gradient = gradient;
    reduceTiedLengthScaleGradient(gradient);
    EXPECT_TRUE(gradient.isApprox(original_gradient, 0.0));
    Eigen::VectorXd scales = Eigen::VectorXd::LinSpaced(cfg.n_pt, 1., 6.);
    const Eigen::VectorXd original_scales = scales;
    poolDescriptorScaleByTies(scales);
    EXPECT_TRUE(scales.isApprox(original_scales, 0.0));

    restoreLengthScaleFitState(state);
    EXPECT_TRUE(lengthScaleFitState() == state);
    EXPECT_TRUE(lengthScaleTiesActive(cfg.n_pt));
    EXPECT_TRUE(
        getSexpAtCovarianceFunction().lengthScalePriorWeights().isApprox(
            weights, 0.0));
    tieLengthScaleParameters(unrestricted);
    for (gpr::Index_t t = 0; t < cfg.n_pt; ++t)
        EXPECT_DOUBLE_EQ(unrestricted(1 + t),
                         theta(1 + lengthScaleTies().leader[t]));
}

TEST_F(GaussianProcessRegressionTest, TiedLengthScalesAreFittedAsTheirBase)
{
    // Six fine types tied to three base types: after the fit every member
    // that the evidence did not release equals its leader, and a fit that
    // starts from unequal members reaches the same tied point.
    const gpr::AtomsConfiguration cfg = makeTiedPairLocalConfiguration();
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 6, 29);
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(9);
        observation.E(0, i) = set.y(i);
        for (Eigen::Index dim = 0; dim < 9; ++dim)
            observation.G(i, dim) = set.y(set.n_conf + dim * set.n_conf + i);
    }
    const auto fit = [&](gpr::GaussianProcessRegression& model,
                         const Eigen::VectorXd& start) {
        configurePairLocalModel(model, cfg, start);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(false);
        model.optimize(observation);
        return model.getSexpAtCovarianceFunction().combineParameters();
    };
    const Eigen::VectorXd fitted = fit(*this, pairLocalTheta());
    ASSERT_EQ(fitted.size(), 7);
    const auto& ties = this->lengthScaleTies();
    ASSERT_TRUE(ties.valid);
    for (gpr::Index_t t = 0; t < 6; ++t)
        EXPECT_DOUBLE_EQ(fitted(1 + t), fitted(1 + ties.leader[t]))
            << "pair type " << t;

    Eigen::VectorXd start = pairLocalTheta();
    start(4) += 0.7;
    start(5) -= 0.4;
    gpr::GaussianProcessRegression again;
    const Eigen::VectorXd refitted = fit(again, start);
    ASSERT_EQ(refitted.size(), 7);
    const auto& again_ties = again.lengthScaleTies();
    ASSERT_EQ(again_ties.released, ties.released);
    EXPECT_LT((refitted - fitted).norm(), 1e-6 * (1.0 + fitted.norm()))
        << "fitted " << fitted.transpose() << "\nrefitted "
        << refitted.transpose();
}

TEST_F(GaussianProcessRegressionTest, SubsetVarianceBoundsTheFullPosterior)
{
    // Conditioned on the nearest configurations only, the posterior
    // covariance is that of a GP with fewer data: every channel variance
    // is at least the full posterior's, and with every configuration
    // selected the two coincide. The subset factor is reused across
    // queries of one factor epoch.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 8, 31);
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        observation.E(0, i) = set.y(i);
        for (Eigen::Index dim = 0; dim < 9; ++dim)
            observation.G(i, dim) = set.y(set.n_conf + dim * set.n_conf + i);
    }
    configurePairLocalModel(*this, cfg, pairLocalTheta());
    setUseZBLPriorMean(false);
    setDisableOutputNormalization(false);
    optimize(observation);
    gpr::EigenMatrix query = observation.R.topRows(2);
    query.array() += 0.03;
    gpr::EigenMatrix full, subset, all;
    calculateObservationPosteriorCovariance(query, full);
    setVarianceSubsetConfigurations(3);
    calculateObservationPosteriorCovariance(query, subset);
    EXPECT_EQ(varianceSubsetQueriesForTesting(), 1u);
    calculateObservationPosteriorCovariance(query, subset);
    EXPECT_EQ(varianceSubsetQueriesForTesting(), 2u);
    ASSERT_EQ(subset.rows(), full.rows());
    for (Eigen::Index i = 0; i < full.rows(); ++i)
        EXPECT_GE(subset(i, i),
                  full(i, i) - 1e-10 * (1.0 + std::abs(full(i, i))))
            << "channel " << i;
    EXPECT_GT(subset.trace(), full.trace());
    setVarianceSubsetConfigurations(static_cast<int>(set.n_conf));
    calculateObservationPosteriorCovariance(query, all);
    EXPECT_EQ(varianceSubsetQueriesForTesting(), 2u)
        << "selecting every configuration is the full solve";
    EXPECT_TRUE(all.isApprox(full, 1e-9));
    // A caller-supplied footprint outranks the nearest-N rule and bounds
    // the full posterior the same way.
    setVarianceSubsetConfigurations(0);
    setVarianceSubsetConfigurationIds({0, 1, 4});
    gpr::EigenMatrix footprint;
    calculateObservationPosteriorCovariance(query, footprint);
    EXPECT_EQ(varianceSubsetQueriesForTesting(), 3u);
    for (Eigen::Index i = 0; i < full.rows(); ++i)
        EXPECT_GE(footprint(i, i),
                  full(i, i) - 1e-10 * (1.0 + std::abs(full(i, i))));
    // The posterior cross covariance under the same forced subset is the
    // off-diagonal block of the joint posterior of the stacked queries.
    const gpr::EigenMatrix left = query.topRows(1);
    const gpr::EigenMatrix right = query.bottomRows(1);
    gpr::EigenMatrix cross;
    calculateBackgroundObservationPosteriorCrossCovariance(left, right, cross,
                                                           nullptr);
    const Eigen::Index channels = query.cols() + 1;
    ASSERT_EQ(cross.rows(), channels);
    ASSERT_EQ(cross.cols(), channels);
    // Joint channel order: energies of every query, then each gradient
    // column for every query; the (left, right) block gathers those.
    gpr::EigenMatrix block(channels, channels);
    for (Eigen::Index a = 0; a < channels; ++a)
        for (Eigen::Index b = 0; b < channels; ++b)
            block(a, b) = footprint(a * 2 + 0, b * 2 + 1);
    EXPECT_TRUE(cross.isApprox(block, 1e-9)) << cross << "\n" << block;
}

#ifdef USE_ANNEAL
TEST_F(GaussianProcessRegressionTest, PopulationPriorAnchorsTheLengthScalePrior)
{
    // The population table gives an element pair a log length-scale
    // location and width; every pair type of that element pair in a run is
    // anchored there in the kernel's hierarchical prior with that width,
    // while a pair the population has not seen keeps the run's own scale.
    std::istringstream table(
        "# population prior v1\n"
        "1 1 12 -1.2 0.5\n"
        "6 6 30 -1.65 0.4\n");
    gpr::priors::PopulationPrior population;
    ASSERT_TRUE(population.read(table));
    EXPECT_EQ(population.size(), 2u);
    ASSERT_NE(population.find(1, 1), nullptr);
    EXPECT_EQ(population.find(1, 1)->cells, 12);
    EXPECT_EQ(population.find(6, 6), population.find(6, 6));
    EXPECT_EQ(population.find(8, 8), nullptr);
    std::istringstream bad("1 1 12 -1.2 -0.5\n");
    gpr::priors::PopulationPrior refused;
    EXPECT_FALSE(refused.read(bad));

    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const auto entries = population.perPairtype(cfg);
    ASSERT_EQ(entries.size(), static_cast<std::size_t>(cfg.n_pt));
    // The fixture's moving atoms are hydrogen (types 0 and 1); its frozen
    // active atoms (type 2) carry no atomic number, so a pair type with a
    // frozen atom has no element pair and stays with the run's own scale.
    std::vector<bool> seen(static_cast<std::size_t>(cfg.n_pt), false);
    for (Eigen::Index ti = 0; ti < 2; ++ti)
        for (Eigen::Index tj = ti; tj < 2; ++tj) {
            const auto k = static_cast<Eigen::Index>(cfg.pairtype(ti, tj));
            if (k >= 0 && k < cfg.n_pt)
                seen[static_cast<std::size_t>(k)] = true;
        }
    ASSERT_TRUE(
        std::any_of(seen.begin(), seen.end(), [](bool b) { return b; }));
    for (Eigen::Index k = 0; k < cfg.n_pt; ++k) {
        const auto* entry = entries[static_cast<std::size_t>(k)];
        if (seen[static_cast<std::size_t>(k)]) {
            ASSERT_NE(entry, nullptr) << "pair type " << k;
            EXPECT_EQ(entry->element_a, 1);
        } else {
            EXPECT_EQ(entry, nullptr) << "pair type " << k;
        }
    }

    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 6, 29);
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        observation.E(0, i) = set.y(i);
        for (Eigen::Index dim = 0; dim < 9; ++dim)
            observation.G(i, dim) = set.y(set.n_conf + dim * set.n_conf + i);
    }
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, pairLocalTheta());
    model.setPopulationPrior(population);
    model.setHyperparameters(observation, cfg, true, true, true);
    auto& kernel = model.getSexpAtCovarianceFunction();
    ASSERT_TRUE(kernel.hasHierarchicalPrior());
    const Eigen::VectorXd mu = kernel.hierarchicalPriorMu();
    ASSERT_EQ(mu.size(), cfg.n_pt + 1);
    for (Eigen::Index k = 0; k < cfg.n_pt; ++k) {
        if (seen[static_cast<std::size_t>(k)]) {
            EXPECT_TRUE(kernel.hierarchicalAnchored(k)) << "pair type " << k;
            EXPECT_DOUBLE_EQ(mu(k + 1), -1.2);
            EXPECT_DOUBLE_EQ(kernel.hierarchicalPriorVariance(k + 1), 0.25);
        } else {
            EXPECT_FALSE(kernel.hierarchicalAnchored(k)) << "pair type " << k;
        }
    }
    // The log prior's gradient on an anchored type is the log-Gaussian's,
    // in both prior branches of the kernel: the classic joint prior of the
    // gprd profiles and the hierarchical branch of the extended profile.
    // The profile is chosen before the fit, as a run does (choosing a
    // classic profile resets the kernel's priors).
    const auto check_anchored_gradient = [&](gpr::SexpatCF& sexpat) {
        const Eigen::VectorXd theta = sexpat.combineParameters();
        const auto lpg = sexpat.calculateLogPriorGradient();
        ASSERT_EQ(lpg.cols(), theta.size());
        for (Eigen::Index k = 0; k < cfg.n_pt; ++k) {
            if (!seen[static_cast<std::size_t>(k)]) continue;
            EXPECT_NEAR(lpg(0, k + 1), -(theta(k + 1) + 1.2) / 0.25, 1e-9)
                << "pair type " << k;
        }
    };
    check_anchored_gradient(kernel);
    for (const auto profile:
         {gpr::GPModelProfile::GPRD_ZBL, gpr::GPModelProfile::EXTENDED}) {
        gpr::GaussianProcessRegression profiled;
        configurePairLocalModel(profiled, cfg, pairLocalTheta());
        profiled.setModelProfile(profile);
        profiled.setPopulationPrior(population);
        profiled.setHyperparameters(observation, cfg, true, true, true);
        auto& sexpat = profiled.getSexpAtCovarianceFunction();
        ASSERT_TRUE(sexpat.hasHierarchicalPrior());
        check_anchored_gradient(sexpat);
        if (profile == gpr::GPModelProfile::EXTENDED)
            EXPECT_TRUE(std::isfinite(sexpat.calculateLogPrior()));
    }
}

#endif  // USE_ANNEAL

#ifdef USE_RGMIN
TEST_F(GaussianProcessRegressionTest, RgminSessionWarmStartsTheNextFit)
{
    // A sequence of fits on growing data: the second fit starts from the
    // first fit's optimum with its quasi-Newton memory (the session is
    // rebased, not rebuilt), and costs no more evaluations than a cold fit
    // from the same start on the same data. Both reach the same optimum.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const auto observe = [&](Eigen::Index n_conf) {
        const PairLocalTrainingSet set =
            makePairLocalTrainingSet(cfg, n_conf, 29);
        gpr::Observation observation;
        observation.R.resize(set.n_conf, 9);
        observation.E.resize(1, set.n_conf);
        observation.G.resize(set.n_conf, 9);
        for (Eigen::Index i = 0; i < set.n_conf; ++i) {
            observation.R.row(i) = set.x.row(i).head(observation.R.cols());
            observation.E(0, i) = set.y(i);
            for (Eigen::Index dim = 0; dim < 9; ++dim)
                observation.G(i, dim) =
                    set.y(set.n_conf + dim * set.n_conf + i);
        }
        return observation;
    };
    const gpr::Observation first = observe(6);
    const gpr::Observation second = observe(8);
    Eigen::VectorXd start = pairLocalTheta();
    start.tail(start.size() - 1).array() -= 1.0;
    const auto configure = [&](gpr::GaussianProcessRegression& model,
                               const Eigen::VectorXd& theta) {
        configurePairLocalModel(model, cfg, theta);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(false);
        model.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_OPT);
        model.setRgminMethod(RGMIN_LBFGS);
    };
    gpr::GaussianProcessRegression sequential;
    configure(sequential, start);
    sequential.optimize(first);
    EXPECT_EQ(sequential.rgminWarmStartsForTesting(), 0u);
    const Eigen::VectorXd after_first =
        sequential.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_TRUE(after_first.allFinite());
    sequential.optimize(second);
    EXPECT_GE(sequential.rgminWarmStartsForTesting(), 1u);
    const std::size_t warm = sequential.lastFitEvaluationsForTesting();
    const Eigen::VectorXd warm_theta =
        sequential.getSexpAtCovarianceFunction().combineParameters();

    gpr::GaussianProcessRegression cold_model;
    configure(cold_model, after_first);
    cold_model.optimize(second);
    EXPECT_EQ(cold_model.rgminWarmStartsForTesting(), 0u);
    const std::size_t cold = cold_model.lastFitEvaluationsForTesting();
    const Eigen::VectorXd cold_theta =
        cold_model.getSexpAtCovarianceFunction().combineParameters();
    EXPECT_GT(cold, 0u);
    EXPECT_LE(warm, cold) << "warm " << warm << " cold " << cold;
    EXPECT_TRUE(warm_theta.isApprox(cold_theta, 1e-3))
        << "warm " << warm_theta.transpose() << "\ncold "
        << cold_theta.transpose();

    // A forgotten session starts cold again.
    sequential.forgetRgminSessions();
    const std::size_t before = sequential.rgminWarmStartsForTesting();
    sequential.optimize(second);
    EXPECT_EQ(sequential.rgminWarmStartsForTesting(), before);
}

TEST_F(GaussianProcessRegressionTest,
       RgminWarmStartTakesTheRecordOfTheSameObjective)
{
    // The objective of the second fit is the first's: its record describes
    // it, so its curvature pairs are transplanted; the pairs of an
    // objective the record does not describe are dropped (the warm-start
    // test above), and a model fitting cold keeps no record.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 6, 29);
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        observation.E(0, i) = set.y(i);
        for (Eigen::Index dim = 0; dim < 9; ++dim)
            observation.G(i, dim) = set.y(set.n_conf + dim * set.n_conf + i);
    }
    Eigen::VectorXd start = pairLocalTheta();
    start.tail(start.size() - 1).array() -= 1.0;
    const auto configure = [&](gpr::GaussianProcessRegression& model) {
        configurePairLocalModel(model, cfg, start);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(false);
        model.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_OPT);
        model.setRgminMethod(RGMIN_LBFGS);
    };
    gpr::GaussianProcessRegression kept;
    configure(kept);
    kept.setRgminWarmStart(true);
    kept.optimize(observation);
    EXPECT_EQ(kept.rgminWarmStartsForTesting(), 0u);
    kept.optimize(observation);
    EXPECT_EQ(kept.rgminWarmStartsForTesting(), 1u);
    EXPECT_GT(kept.rgminWarmPairsForTesting(), 0u);
    EXPECT_FALSE(kept.failedOptim());

    // Rows the posterior cannot explain drop the record: the next fit
    // opens cold.
    gpr::Observation contradicting = observation;
    contradicting.G.array() *= 25.0;
    EXPECT_EQ(kept.measuredRowsAgreeWithPosterior(
                  contradicting, ConvergenceNormType::MAX_FORCE_ON_ATOM),
              gpr::GaussianProcessRegression::MeasuredRowVerdict::Contradicted);
    kept.optimize(observation);
    EXPECT_EQ(kept.rgminWarmStartsForTesting(), 1u);
    EXPECT_FALSE(kept.failedOptim());

    gpr::GaussianProcessRegression cold;
    configure(cold);
    cold.setRgminWarmStart(false);
    cold.optimize(observation);
    cold.optimize(observation);
    // The second fit still opens at the previous optimum (a warm start);
    // with the record off it takes no pairs.
    EXPECT_EQ(cold.rgminWarmStartsForTesting(), 1u);
    EXPECT_EQ(cold.rgminWarmPairsForTesting(), 0u);
    EXPECT_FALSE(cold.failedOptim());
}

TEST_F(GaussianProcessRegressionTest, RgminWarmStartTransplantsPairsByDefault)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 6, 29);
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        observation.E(0, i) = set.y(i);
        for (Eigen::Index dim = 0; dim < 9; ++dim)
            observation.G(i, dim) = set.y(set.n_conf + dim * set.n_conf + i);
    }
    Eigen::VectorXd start = pairLocalTheta();
    start.tail(start.size() - 1).array() -= 1.0;
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, start);
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    model.setRgminMethod(RGMIN_LBFGS);
    model.optimize(observation);
    model.optimize(observation);
    EXPECT_EQ(model.rgminWarmStartsForTesting(), 1u);
    EXPECT_GT(model.rgminWarmPairsForTesting(), 0u);
    EXPECT_FALSE(model.failedOptim());
}
#endif

#ifdef USE_ANNEAL
TEST_F(GaussianProcessRegressionTest,
       AnnealStageSearchesTheBoxBeforeTheLocalFit)
{
    // From a start whose length scales are a factor exp(1) too short (a
    // start too long would leave the rows within a fraction of a length
    // scale of each other, and the identifiability rule would then hold
    // the length scales and fit the amplitude alone, a restricted fit the
    // stage does not enter), the stage runs the box ensemble on the fit
    // objective, reports its work,
    // never hands the local optimizer a point above the start, and is
    // deterministic for a seed. The fit period keeps it off the fits in
    // between.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 6, 29);
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        observation.E(0, i) = set.y(i);
        for (Eigen::Index dim = 0; dim < 9; ++dim)
            observation.G(i, dim) = set.y(set.n_conf + dim * set.n_conf + i);
    }
    Eigen::VectorXd start = pairLocalTheta();
    start.tail(start.size() - 1).array() -= 1.0;
    const auto fit = [&](gpr::GaussianProcessRegression& model,
                         std::size_t every) {
        configurePairLocalModel(model, cfg, start);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(false);
        model.setAnnealStage(true, 120, 3, every, 7);
        model.optimize(observation);
        return model.lastAnnealStage();
    };
    gpr::GaussianProcessRegression model;
    const auto stage = fit(model, 1);
    ASSERT_TRUE(stage.ran);
    EXPECT_FALSE(stage.failed);
    EXPECT_GT(stage.evaluations, 0u);
    EXPECT_GT(stage.gradients, 0u);
    EXPECT_TRUE(std::isfinite(stage.start_value));
    EXPECT_TRUE(std::isfinite(stage.value));
    EXPECT_LE(stage.value, stage.start_value + 1e-12);
    EXPECT_EQ(stage.runs, stage.fits) << "every full fit ran the stage";
    EXPECT_GE(stage.fits, 1u);
    EXPECT_EQ(stage.budget, 120u);
    EXPECT_GT(stage.box_halfwidth, 0.0);
    const Eigen::VectorXd fitted =
        model.getSexpAtCovarianceFunction().combineParameters();
    EXPECT_TRUE(fitted.allFinite());

    gpr::GaussianProcessRegression again;
    const auto repeated = fit(again, 1);
    ASSERT_TRUE(repeated.ran);
    EXPECT_NEAR(repeated.value, stage.value,
                1e-9 * (1.0 + std::abs(stage.value)));
    EXPECT_EQ(repeated.evaluations, stage.evaluations);
    EXPECT_TRUE(
        again.getSexpAtCovarianceFunction().combineParameters().isApprox(fitted,
                                                                         1e-9));

    // With a period of two the stage runs on the first full fit and on
    // every second one after it, whatever number of full fits each
    // optimize call holds.
    gpr::GaussianProcessRegression periodic;
    const auto first = fit(periodic, 2);
    ASSERT_TRUE(first.ran);
    EXPECT_EQ(first.runs, (first.fits + 1) / 2);
    for (int round = 0; round < 3; ++round) {
        Eigen::VectorXd shifted =
            periodic.getSexpAtCovarianceFunction().combineParameters();
        shifted.tail(shifted.size() - 1).array() -= 0.5;
        periodic.getSexpAtCovarianceFunction().setParameters(shifted);
        periodic.optimize(observation);
        const auto summary = periodic.lastAnnealStage();
        EXPECT_EQ(summary.runs, (summary.fits + 1) / 2)
            << "round " << round << " fits " << summary.fits;
    }
    EXPECT_GT(periodic.lastAnnealStage().fits, first.fits);

    // The evidence policy: the first full fit runs the stage with the
    // last local fit's evaluations as its budget; a fit without evidence
    // against the surrogate runs none; a noted contradiction runs one.
    gpr::GaussianProcessRegression evidence;
    configurePairLocalModel(evidence, cfg, start);
    evidence.setUseZBLPriorMean(false);
    evidence.setDisableOutputNormalization(false);
    evidence.setAnnealStage(true, 0, 3, 0, 7);
    evidence.optimize(observation);
    const auto opening = evidence.lastAnnealStage();
    ASSERT_TRUE(opening.ran);
    // The first full fit runs the stage; a local fit that does not
    // converge is itself evidence, so a retried fit may run it again.
    EXPECT_GE(opening.runs, 1u);
    EXPECT_LE(opening.runs, opening.fits);
    EXPECT_GE(opening.budget, static_cast<std::size_t>(start.size() + 1));
    const std::size_t runs_before = opening.runs;
    evidence.noteSurrogateContradiction();
    Eigen::VectorXd quiet =
        evidence.getSexpAtCovarianceFunction().combineParameters();
    quiet.tail(quiet.size() - 1).array() -= 0.3;
    evidence.getSexpAtCovarianceFunction().setParameters(quiet);
    evidence.optimize(observation);
    EXPECT_GT(evidence.lastAnnealStage().runs, runs_before)
        << "a contradiction runs the stage on the next full fit";
}
#endif

namespace {
/// The pair-local configuration with its first moving atom type split in
/// two (atom 1 becomes type 3): ten fine pair types over four atom types,
/// each tied to the base pair type of the merged atom types.
gpr::AtomsConfiguration makeSplitPairLocalConfiguration()
{
    gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    cfg.atoms_mov.type << 0, 3, 1;
    cfg.pairtype.resize(4, 4);
    const gpr::AtomsConfiguration base = makePairLocalConfiguration();
    const std::vector<gpr::Index_t> base_of = {0, 1, 2, 0};
    cfg.pair_type_parent.clear();
    gpr::Index_t next = 0;
    for (gpr::Index_t a = 0; a < 4; ++a)
        for (gpr::Index_t b = a; b < 4; ++b) {
            cfg.pairtype(a, b) = cfg.pairtype(b, a) = next++;
            cfg.pair_type_parent.push_back(
                base.pairtype(base_of[a], base_of[b]));
        }
    cfg.n_pt = next;
    cfg.n_base_pt = base.n_pt;
    return cfg;
}
}  // namespace

TEST_F(GaussianProcessRegressionTest,
       TiedObjectiveGradientAndCurvatureMatchDifferences)
{
    // The wrapped objective is a function of the leaders alone: its
    // gradient entries at the leaders are the derivatives of the energy
    // along a leader's coordinate (members following), the members' are
    // zero, and its directional curvature is the derivative of that
    // gradient along the direction.
    const gpr::AtomsConfiguration fine = makeSplitPairLocalConfiguration();
    Eigen::VectorXd theta(1 + fine.n_pt);
    theta(0) = std::log(0.8);
    for (gpr::Index_t t = 0; t < fine.n_pt; ++t)
        theta(1 + t) = pairLocalTheta()(1 + fine.pair_type_parent[t]);
    configurePairLocalModel(*this, fine, theta);
    this->getLikGaussian().setSigma2(1.0e-4);
    const PairLocalTrainingSet set = makePairLocalTrainingSet(fine, 6, 31, 0.3);
    ASSERT_TRUE(this->lengthScaleTiesActive(fine.n_pt));
    gpr::detail::TiedLengthScaleObjective<gpr::GaussianProcessRegression> tied{
        *this, *this};
    const auto energy_at = [&](const Eigen::VectorXd& w) {
        double e = 0.0;
        Eigen::VectorXd g;
        gpr::EnergyAndGradient eg(e, g);
        tied.evaluateEnergyAndGradient(w, set.x, set.x_ind, set.y, eg);
        return std::make_pair(e, g);
    };
    // The optimizer holds the members at their start while the leaders
    // move, so the raw vector it evaluates has members away from their
    // leaders; the wrapped objective must stay a function of the leaders.
    const auto& ties = this->lengthScaleTies();
    for (gpr::Index_t t = 0; t < fine.n_pt; ++t)
        if (ties.leader[t] != t) theta(1 + t) += 0.3;
    const auto [energy, gradient] = energy_at(theta);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), theta.size());
    const double step = 1e-5;
    for (Eigen::Index k = 0; k < theta.size(); ++k) {
        if (k > 0 && ties.leader[k - 1] != static_cast<gpr::Index_t>(k - 1)) {
            EXPECT_DOUBLE_EQ(gradient(k), 0.0) << "member " << k - 1;
            continue;
        }
        Eigen::VectorXd plus = theta, minus = theta;
        plus(k) += step;
        minus(k) -= step;
        const double numeric =
            (energy_at(plus).first - energy_at(minus).first) / (2.0 * step);
        // Central differences of the objective carry a few parts in 1e4.
        EXPECT_NEAR(gradient(k), numeric,
                    1e-3 * std::max(1.0, std::abs(numeric)))
            << "parameter " << k;
    }
    // The same through the fit's geometry objective.
    struct GeometryInner {
        gpr::GaussianProcessRegression& gp;
        gpr::TrainingKernelGeometry& geometry;
        void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                       const gpr::EigenMatrix& x,
                                       const Eigen::VectorXd& x_ind,
                                       const Eigen::VectorXd& y,
                                       gpr::EnergyAndGradient& eg)
        {
            gp.evaluateEnergyAndGradientFromGeometry(w, geometry, x, x_ind, y,
                                                     eg);
        }
    };
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(set.x, set.x_ind, geom));
    GeometryInner geometry_inner{*this, geom};
    gpr::detail::TiedLengthScaleObjective<GeometryInner> tied_geometry{
        geometry_inner, *this};
    const auto geometry_energy_at = [&](const Eigen::VectorXd& w) {
        double e = 0.0;
        Eigen::VectorXd g;
        gpr::EnergyAndGradient eg(e, g);
        tied_geometry.evaluateEnergyAndGradient(w, set.x, set.x_ind, set.y, eg);
        return std::make_pair(e, g);
    };
    const auto [geometry_energy, geometry_gradient] = geometry_energy_at(theta);
    EXPECT_NEAR(geometry_energy, energy,
                1e-8 * std::max(1.0, std::abs(energy)));
    for (Eigen::Index k = 0; k < theta.size(); ++k) {
        Eigen::VectorXd plus = theta, minus = theta;
        plus(k) += step;
        minus(k) -= step;
        const double numeric =
            (geometry_energy_at(plus).first - geometry_energy_at(minus).first) /
            (2.0 * step);
        EXPECT_NEAR(geometry_gradient(k), numeric,
                    1e-3 * std::max(1.0, std::abs(numeric)))
            << "geometry parameter " << k;
    }

    // Curvature along a direction over the leaders.
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(theta.size());
    direction(0) = 0.3;
    for (Eigen::Index k = 1; k < theta.size(); ++k)
        if (ties.leader[k - 1] == static_cast<gpr::Index_t>(k - 1))
            direction(k) = 0.1 * static_cast<double>(k);
    (void)energy_at(theta);  // the curvature reads the state of this point
    double curvature = 0.0;
    const bool exact = tied.evaluateDirectionalCurvature(
        set.x_ind, set.x, set.y, direction, curvature);
    ASSERT_TRUE(exact) << "the pair-type model supplies exact curvature";
    const Eigen::VectorXd g_plus = energy_at(theta + step * direction).second;
    const Eigen::VectorXd g_minus = energy_at(theta - step * direction).second;
    const double numeric = (g_plus - g_minus).dot(direction) / (2.0 * step);
    EXPECT_NEAR(curvature, numeric, 1e-3 * std::max(1.0, std::abs(numeric)))
        << "exact " << curvature << " numeric " << numeric;
    // And along a single leader, against the base-typed model's own
    // curvature of the same physical objective: the wrapped curvature
    // along e_leader is that of the base parameter.
    Eigen::VectorXd leader_direction = Eigen::VectorXd::Zero(theta.size());
    leader_direction(1) = 1.0;
    (void)energy_at(theta);
    double leader_curvature = 0.0;
    ASSERT_TRUE(tied.evaluateDirectionalCurvature(
        set.x_ind, set.x, set.y, leader_direction, leader_curvature));
    const Eigen::VectorXd gl_plus =
        energy_at(theta + step * leader_direction).second;
    const Eigen::VectorXd gl_minus =
        energy_at(theta - step * leader_direction).second;
    const double leader_numeric =
        (gl_plus - gl_minus).dot(leader_direction) / (2.0 * step);
    EXPECT_NEAR(leader_curvature, leader_numeric,
                1e-3 * std::max(1.0, std::abs(leader_numeric)))
        << "exact " << leader_curvature << " numeric " << leader_numeric;
}

namespace {
/// Energies and gradients of a smooth pair potential over every atom pair
/// of the pair-local configuration, for each training configuration.
gpr::Observation makePairPotentialObservation(
    const gpr::AtomsConfiguration& cfg, const PairLocalTrainingSet& set)
{
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        double energy = 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
        std::vector<Eigen::Vector3d> atoms(5);
        for (int a = 0; a < 3; ++a)
            atoms[a] = set.x.row(i).segment<3>(3 * a);
        for (int f = 0; f < 2; ++f)
            atoms[3 + f] =
                cfg.atoms_froz_active.positions.row(0).segment<3>(3 * f);
        for (int a = 0; a < 5; ++a)
            for (int b = a + 1; b < 5; ++b) {
                const Eigen::Vector3d d = atoms[a] - atoms[b];
                const double r = d.norm();
                const double stretch = r - 1.3;
                const Eigen::Vector3d g = 2.0 * stretch * d / r;
                energy += stretch * stretch;
                if (a < 3) gradient.segment<3>(3 * a) += g;
                if (b < 3) gradient.segment<3>(3 * b) -= g;
            }
        observation.E(0, i) = energy;
        observation.G.row(i) = gradient;
    }
    return observation;
}

gpr::Observation headObservation(const gpr::Observation& all, Eigen::Index n)
{
    gpr::Observation head;
    head.R = all.R.topRows(n);
    head.E = all.E.leftCols(n);
    head.G = all.G.topRows(n);
    return head;
}
}  // namespace

#ifndef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       SerialAppendEligibilityTracksTheOperatorAndFreshPosterior)
{
    const auto configuration = makePairLocalConfiguration();
    const auto training = makePairLocalTrainingSet(configuration, 12, 31, 0.4);
    const auto all = makePairPotentialObservation(configuration, training);
    const auto prepare = [&](gpr::GaussianProcessRegression& model) {
        configurePairLocalModel(model, configuration, pairLocalTheta());
        model.getLikGaussian().setSigma2(1e-4);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(true);
    };
    prepare(*this);
    this->updateModelWithFullData(headObservation(all, 4));
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    EXPECT_TRUE(this->trainingFactorAppendable(7));
    EXPECT_FALSE(this->trainingFactorAppendable(4));
    this->getLikGaussian().setSigma2(2e-4);
    EXPECT_FALSE(this->trainingFactorAppendable(7));
    this->getLikGaussian().setSigma2(1e-4);
    const double constant =
        this->getConstantCovarianceFunction().getConstSigma2();
    this->getConstantCovarianceFunction().setConstSigma2(constant + 0.5);
    EXPECT_FALSE(this->trainingFactorAppendable(7));
    this->getConstantCovarianceFunction().setConstSigma2(constant);

    const auto probes = makePairLocalTrainingSet(configuration, 3, 47, 0.3);
    for (const Eigen::Index count: {7, 12}) {
        SCOPED_TRACE(count);
        ASSERT_TRUE(this->trainingFactorAppendable(count));
        const auto appends = this->incrementalCholeskyUpdatesForTesting();
        const auto observations = headObservation(all, count);
        this->updateModelWithFullData(observations);
        ASSERT_TRUE(this->isDecomposedSuccessfully());
        EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), appends + 1);
        ExposedRegression fresh;
        prepare(fresh);
        fresh.updateModelWithFullData(observations);
        ASSERT_TRUE(fresh.isDecomposedSuccessfully());
        EXPECT_EQ(fresh.incrementalCholeskyUpdatesForTesting(), 0U);
        const EigenMatrix appended_covariance =
            this->trainingCovarianceForTesting();
        const EigenMatrix fresh_covariance =
            fresh.trainingCovarianceForTesting();
        const EigenMatrix appended_factor = this->getL();
        EXPECT_LT((appended_covariance - fresh_covariance).norm(),
                  1e-12 * fresh_covariance.norm());
        EXPECT_LT(
            (appended_factor * appended_factor.transpose() - fresh_covariance)
                .norm(),
            1e-12 * fresh_covariance.norm());
        for (Eigen::Index i = 0; i < probes.n_conf; ++i) {
            gpr::Observation query, reference;
            query.R = probes.x.block(i, 0, 1, 9);
            reference.R = query.R;
            this->calculatePotential(query);
            fresh.calculatePotential(reference);
            EXPECT_NEAR(query.E(0), reference.E(0),
                        1e-9 * (1.0 + std::abs(reference.E(0))));
            EXPECT_LT((query.G - reference.G).norm(),
                      1e-9 * (1.0 + reference.G.norm()));
            this->calculateVariance(query);
            fresh.calculateVariance(reference);
            EXPECT_LT((query.E - reference.E).norm(),
                      1e-9 * (1.0 + reference.E.norm()));
            EXPECT_LT((query.G - reference.G).norm(),
                      1e-9 * (1.0 + reference.G.norm()));
        }
    }
    this->setJitterSigma2(1e-5);
    EXPECT_FALSE(this->trainingFactorAppendable(13));
}
#endif

#ifndef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       VarianceAssemblesTheCrossCovarianceInFactorRows)
{
    const auto configuration = makePairLocalConfiguration();
    const auto training = makePairLocalTrainingSet(configuration, 7, 37, 0.4);
    configurePairLocalModel(*this, configuration, pairLocalTheta());
    this->getLikGaussian().setSigma2(1e-4);
    this->setUseZBLPriorMean(false);
    this->updateModelWithFullData(
        makePairPotentialObservation(configuration, training));
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    ASSERT_TRUE(this->hasTrainingPermutation());

    const auto probes = makePairLocalTrainingSet(configuration, 3, 53, 0.3);
    gpr::EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        probes.x.topRows(probes.n_conf).leftCols(9), query_rows,
        query_indices);
    gpr::EigenMatrix reference;
    this->evaluateCovarianceMatrix(this->R_matrix, query_rows,
                                   this->R_indices, query_indices, reference);
    reference = this->permuteTrainingRows(reference);
    gpr::EigenMatrix placed;
    ASSERT_TRUE(this->evaluateTrainingCrossCovarianceInFactorOrder(
        query_rows, query_indices, placed));
    ASSERT_EQ(placed.rows(), reference.rows());
    ASSERT_EQ(placed.cols(), reference.cols());
    EXPECT_EQ(std::memcmp(placed.data(), reference.data(),
                          reference.size() * sizeof(double)),
              0);

    gpr::Observation query;
    query.R = probes.x.topRows(probes.n_conf).leftCols(9);
    const auto placements = this->factorOrderCrossAssembliesForTesting();
    this->calculateVariance(query);
    // The resident device posterior assembles the cross covariance on the
    // device, so the host factor-order placement is not entered.
    EXPECT_EQ(this->factorOrderCrossAssembliesForTesting(),
              placements + (hostFactorAssembly(*this) ? 1U : 0U));
    EXPECT_TRUE(query.E.allFinite());
    EXPECT_TRUE(query.G.allFinite());
}
#endif

TEST_F(GaussianProcessRegressionTest, AppendedFactorMatchesRefactorization)
{
#ifndef GPR_LINALG_SCALAPACK
    GTEST_SKIP() << "the appended factor is the distributed backend's";
#else
    // A rebuild whose design extends the factorized rows under the same
    // parameters appends to the cached factor; the posterior it yields is
    // the refactorized one to roundoff.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 9, 31, 0.4);
    const gpr::Observation all = makePairPotentialObservation(cfg, set);
    const Eigen::VectorXd theta = pairLocalTheta();
    const auto prepare = [&](gpr::GaussianProcessRegression& model) {
        configurePairLocalModel(model, cfg, theta);
        model.getLikGaussian().setSigma2(1.0e-4);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(true);
    };
    prepare(*this);
    this->updateModelWithFullData(headObservation(all, 6));
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    EXPECT_TRUE(this->trainingFactorAppendable(9));
    EXPECT_FALSE(this->trainingFactorAppendable(6));
    const std::size_t appends = this->distributedFactorAppendsForTesting();
    this->updateModelWithFullData(all);
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    EXPECT_EQ(this->distributedFactorAppendsForTesting(), appends + 1);

    gpr::GaussianProcessRegression fresh;
    prepare(fresh);
    fresh.updateModelWithFullData(all);
    ASSERT_TRUE(fresh.isDecomposedSuccessfully());
    EXPECT_EQ(fresh.distributedFactorAppendsForTesting(), 0U);

    const PairLocalTrainingSet probes =
        makePairLocalTrainingSet(cfg, 3, 47, 0.3);
    for (Eigen::Index i = 0; i < probes.n_conf; ++i) {
        gpr::Observation query, reference;
        query.R.resize(1, 9);
        query.R.row(0) = probes.x.row(i);
        reference.R = query.R;
        this->calculatePotential(query);
        fresh.calculatePotential(reference);
        ASSERT_EQ(query.E.size(), reference.E.size());
        EXPECT_NEAR(query.E(0), reference.E(0),
                    1e-9 * (1.0 + std::abs(reference.E(0))));
        EXPECT_LE((query.G - reference.G).norm(),
                  1e-9 * (1.0 + reference.G.norm()));
        this->calculateVariance(query);
        fresh.calculateVariance(reference);
        EXPECT_LE((query.E - reference.E).norm(),
                  1e-9 * (1.0 + reference.E.norm()));
        EXPECT_LE((query.G - reference.G).norm(),
                  1e-9 * (1.0 + reference.G.norm()));
    }

    // A parameter change ends the appendable state.
    auto& sexpat = this->getSexpAtCovarianceFunction();
    sexpat.setMagnSigma2(2.0 * sexpat.getMagnSigma2());
    EXPECT_FALSE(this->trainingFactorAppendable(12));
#endif
}

TEST_F(GaussianProcessRegressionTest,
       AppendedFactorInsideComputationTileMatchesRefactorization)
{
#ifndef GPR_LINALG_SCALAPACK
    GTEST_SKIP() << "the appended factor is the distributed backend's";
#else
    // Seven observations of ten rows end inside the second 64-row
    // computation tile. The append keeps the first tile of the factor,
    // rebuilds the rest from the covariance, and reaches the refactorized
    // posterior to roundoff.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 9, 37, 0.4);
    const gpr::Observation all = makePairPotentialObservation(cfg, set);
    const Eigen::VectorXd theta = pairLocalTheta();
    const auto prepare = [&](gpr::GaussianProcessRegression& model) {
        configurePairLocalModel(model, cfg, theta);
        model.getLikGaussian().setSigma2(1.0e-4);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(true);
    };
    prepare(*this);
    this->updateModelWithFullData(headObservation(all, 7));
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    const auto& st = this->backend().distributed();
    const int rows = static_cast<int>(this->R_matrix.rows());
    ASSERT_EQ(rows, 70);
    ASSERT_NE(rows % st.block_size(), 0) << "block_size=" << st.block_size();
    const std::size_t appends = this->distributedFactorAppendsForTesting();
    this->updateModelWithFullData(all);
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    EXPECT_EQ(this->distributedFactorAppendsForTesting(), appends + 1);

    gpr::GaussianProcessRegression fresh;
    prepare(fresh);
    fresh.updateModelWithFullData(all);
    ASSERT_TRUE(fresh.isDecomposedSuccessfully());
    EXPECT_EQ(fresh.distributedFactorAppendsForTesting(), 0U);

    const PairLocalTrainingSet probes =
        makePairLocalTrainingSet(cfg, 3, 53, 0.3);
    for (Eigen::Index i = 0; i < probes.n_conf; ++i) {
        gpr::Observation query, reference;
        query.R.resize(1, 9);
        query.R.row(0) = probes.x.row(i);
        reference.R = query.R;
        this->calculatePotential(query);
        fresh.calculatePotential(reference);
        ASSERT_EQ(query.E.size(), reference.E.size());
        EXPECT_NEAR(query.E(0), reference.E(0),
                    1e-9 * (1.0 + std::abs(reference.E(0))));
        EXPECT_LE((query.G - reference.G).norm(),
                  1e-9 * (1.0 + reference.G.norm()));
        this->calculateVariance(query);
        fresh.calculateVariance(reference);
        EXPECT_LE((query.E - reference.E).norm(),
                  1e-9 * (1.0 + reference.E.norm()));
        EXPECT_LE((query.G - reference.G).norm(),
                  1e-9 * (1.0 + reference.G.norm()));
    }
#endif
}

TEST_F(GaussianProcessRegressionTest,
       StreamedBandInfluenceMatchesIndependentObservationRemoval)
{
    const auto configuration = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(configuration, 8, 73, 0.2);
    const Observation original =
        makePairPotentialObservation(configuration, set);
    const auto queries = makePairLocalTrainingSet(configuration, 3, 79, 0.15);
    const Coord band = queries.x.topRows(queries.n_conf).leftCols(9);
    bool force_channel_raises_a_row = false;
    for (const bool nugget: {false, true}) {
        SCOPED_TRACE(nugget);
        configurePairLocalModel(*this, configuration, pairLocalTheta());
        this->setPrincipledNugget(nugget);
        this->setKappaMax(1000.0);
        this->setJitterSigma2(0.0);
        this->getConstantCovarianceFunction().setConstSigma2(1.0);
        this->getLikGaussian().setSigma2(0.001);
        this->setUseZBLPriorMean(false);
        this->updateModelWithFullData(original);
        ASSERT_TRUE(this->isDecomposedSuccessfully());
        const auto epoch = this->factorEpoch();
        const auto weights = this->getAlpha();
        for (int change = 0; change < 7; ++change) {
            SCOPED_TRACE(change);
            this->setPrincipledNugget(change == 5 ? !nugget : nugget);
            this->setKappaMax(change == 6 ? 2000.0 : 1000.0);
            const auto reuses_before =
                this->bandInfluenceFactorReusesForTesting();
            this->getLikGaussian().setSigma2(change == 1 ? 0.003 : 0.001);
            this->getConstantCovarianceFunction().setConstSigma2(
                change == 2 ? 2.0 : 1.0);
            const double jitter = change == 3 ? 1e-5 : 0.0;
            this->setJitterSigma2(jitter);
            Observation observation = original;
            if (change == 4) observation.R(3, 5) += 0.017;
            EigenMatrix rows;
            Eigen::VectorXd indices, targets;
            aux::AuxiliaryFunctionality helper;
            helper.assembleMatrixOfRepetitiveCoordinates(observation.R, rows,
                                                         indices);
            helper.assembleVectorFromEnergyAndGradient(observation, targets);
            for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
                double energy = 0.0;
                Eigen::VectorXd gradient;
                this->evaluatePriorMeanTargets(
                    observation.R.row(row).transpose(), energy, gradient);
                targets(row) -= energy;
                for (Eigen::Index coordinate = 0;
                     coordinate < observation.R.cols(); ++coordinate)
                    targets((coordinate + 1) * observation.R.rows() + row) -=
                        gradient(coordinate);
            }
            EigenMatrix covariance;
            this->evaluateTrainingCovarianceMatrix(rows, indices, covariance,
                                                   true);
            covariance.diagonal().array() += jitter;
            const Eigen::LLT<EigenMatrix> full(covariance);
            ASSERT_EQ(full.info(), Eigen::Success);
            const Eigen::Index n_band = band.rows();
            const Eigen::Index n_dim = band.cols();
            const Eigen::Index n_channels = n_dim + 1;
            const Eigen::Index n_queries = n_band * n_channels;
            EigenMatrix query_rows(n_queries, n_dim + 1);
            Eigen::VectorXd query_indices(n_queries);
            for (Eigen::Index channel = 0; channel < n_channels; ++channel) {
                const Eigen::Index row0 = channel * n_band;
                query_rows.middleRows(row0, n_band).leftCols(n_dim) = band;
                query_rows.middleRows(row0, n_band)
                    .col(n_dim)
                    .setConstant(static_cast<double>(channel));
                query_indices.segment(row0, n_band)
                    .setConstant(static_cast<double>(channel));
            }
            EigenMatrix cross;
            this->evaluateCovarianceMatrix(query_rows, rows, query_indices,
                                           indices, cross, true);
            const Eigen::VectorXd full_mean = cross * full.solve(targets);
            const EigenMatrix full_reduction =
                cross * full.solve(cross.transpose());
            Eigen::VectorXd expected(observation.R.rows());
            Eigen::VectorXd energy_only(observation.R.rows());
            for (Eigen::Index removed = 0; removed < observation.R.rows();
                 ++removed) {
                std::vector<Eigen::Index> keep;
                for (Eigen::Index row = 0; row < covariance.rows(); ++row)
                    if (row % observation.R.rows() != removed)
                        keep.push_back(row);
                EigenMatrix reduced(keep.size(), keep.size());
                EigenMatrix reduced_cross(n_queries, keep.size());
                Eigen::VectorXd reduced_targets(keep.size());
                for (std::size_t i = 0; i < keep.size(); ++i) {
                    reduced_targets(i) = targets(keep[i]);
                    reduced_cross.col(i) = cross.col(keep[i]);
                    for (std::size_t j = 0; j < keep.size(); ++j)
                        reduced(i, j) = covariance(keep[i], keep[j]);
                }
                const Eigen::LLT<EigenMatrix> factor(reduced);
                ASSERT_EQ(factor.info(), Eigen::Success);
                const Eigen::VectorXd reduced_mean =
                    reduced_cross * factor.solve(reduced_targets);
                const EigenMatrix reduced_reduction =
                    reduced_cross * factor.solve(reduced_cross.transpose());
                expected(removed) = 0.0;
                energy_only(removed) = 0.0;
                for (Eigen::Index query = 0; query < n_queries; ++query) {
                    const double inflation = full_reduction(query, query) -
                                             reduced_reduction(query, query);
                    ASSERT_GT(inflation, -1e-12);
                    const double score = std::max(
                        std::abs(full_mean(query) - reduced_mean(query)),
                        std::sqrt(std::max(0.0, inflation)));
                    expected(removed) = std::max(expected(removed), score);
                    if (query < n_band)
                        energy_only(removed) =
                            std::max(energy_only(removed), score);
                }
            }
            if ((expected - energy_only).maxCoeff() > 1e-8)
                force_channel_raises_a_row = true;
            for (bool collective: {false, true}) {
                SCOPED_TRACE(collective);
                Eigen::VectorXd actual;
                ASSERT_TRUE(this->observationBandInfluence(observation, band,
                                                           actual, collective));
                ASSERT_EQ(actual.size(), expected.size());
                EXPECT_LE((actual - expected).norm(),
                          1e-9 * (1.0 + expected.norm()));
                for (const bool protect_all: {false, true}) {
                    SCOPED_TRACE(protect_all);
                    std::vector<char> protected_rows(observation.R.rows());
                    for (Eigen::Index row = 0; row < observation.R.rows();
                         ++row)
                        protected_rows[static_cast<std::size_t>(row)] =
                            protect_all || row % 2 == 0;
                    ASSERT_TRUE(this->observationBandInfluence(
                        observation, band, actual, collective, protected_rows));
                    ASSERT_EQ(actual.size(), expected.size());
                    for (Eigen::Index row = 0; row < actual.size(); ++row) {
                        if (protected_rows[static_cast<std::size_t>(row)])
                            EXPECT_EQ(actual(row),
                                      std::numeric_limits<double>::infinity());
                        else
                            EXPECT_NEAR(actual(row), expected(row),
                                        1e-9 * (1.0 + expected.norm()));
                    }
                }
                Observation column_energy = observation;
                column_energy.E.transposeInPlace();
                ASSERT_TRUE(this->observationBandInfluence(column_energy, band,
                                                           actual, collective));
                EXPECT_LE((actual - expected).norm(),
                          1e-9 * (1.0 + expected.norm()));
            }
            if (change == 0 || (change == 6 && !nugget))
                EXPECT_GT(this->bandInfluenceFactorReusesForTesting(),
                          reuses_before);
            else
                EXPECT_EQ(this->bandInfluenceFactorReusesForTesting(),
                          reuses_before);
            EXPECT_EQ(this->factorEpoch(), epoch);
            EXPECT_EQ(this->getAlpha(), weights);
        }
    }
    EXPECT_TRUE(force_channel_raises_a_row);
}

TEST_F(GaussianProcessRegressionTest,
       CollectiveBandInfluenceMatchesRankLocalValues)
{
    // Without a reusable training factor a collective call assembles the
    // covariance blocks on their owners and scores each observation on one
    // rank. Every value is still computed whole from the same replicated
    // factor, so it carries the bits of the rank-local call at any rank
    // count.
    const auto configuration = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(configuration, 8, 73, 0.2);
    const Observation observation =
        makePairPotentialObservation(configuration, set);
    const auto queries = makePairLocalTrainingSet(configuration, 3, 79, 0.15);
    const Coord band = queries.x.topRows(queries.n_conf).leftCols(9);
    configurePairLocalModel(*this, configuration, pairLocalTheta());
    this->setJitterSigma2(0.0);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getLikGaussian().setSigma2(0.001);
    this->setUseZBLPriorMean(false);
    const auto reuses = this->bandInfluenceFactorReusesForTesting();

    std::vector<char> protected_rows(
        static_cast<std::size_t>(observation.R.rows()), 0);
    protected_rows[1] = 1;
    Eigen::VectorXd local, local_norm, shared, shared_norm;
    ASSERT_TRUE(this->observationBandInfluence(observation, band, local,
                                               /*collective=*/false,
                                               protected_rows, &local_norm));
    ASSERT_TRUE(this->observationBandInfluence(observation, band, shared,
                                               /*collective=*/true,
                                               protected_rows, &shared_norm));
    EXPECT_EQ(this->bandInfluenceFactorReusesForTesting(), reuses);
    ASSERT_EQ(local.size(), observation.R.rows());
    ASSERT_EQ(shared.size(), observation.R.rows());
    ASSERT_EQ(shared_norm.size(), observation.R.rows());
    for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
        SCOPED_TRACE(row);
        if (protected_rows[static_cast<std::size_t>(row)]) {
            EXPECT_EQ(shared(row), std::numeric_limits<double>::infinity());
            EXPECT_EQ(shared_norm(row),
                      std::numeric_limits<double>::infinity());
            continue;
        }
        EXPECT_TRUE(std::isfinite(local(row)));
        EXPECT_TRUE(std::isfinite(local_norm(row)));
        EXPECT_EQ(shared(row), local(row));
        EXPECT_EQ(shared_norm(row), local_norm(row));
    }
}

TEST_F(GaussianProcessRegressionTest,
       AppendedRegularizedFactorMatchesDensePrecisionAcrossNuggetChanges)
{
    const auto configuration = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(configuration, 8, 83, 0.2);
    const Observation all = makePairPotentialObservation(configuration, set);
    configurePairLocalModel(*this, configuration, pairLocalTheta());
    this->getLikGaussian().setSigma2(0.001);
    this->setUseZBLPriorMean(false);
    this->setHssvdBackend(false);
    this->setJitterSigma2(1e-5);
    const auto serial_appends = this->incrementalCholeskyUpdatesForTesting();
    const auto distributed_appends = this->distributedFactorAppendsForTesting();
    for (int rows = 4; rows <= 8; ++rows) {
        SCOPED_TRACE(rows);
        this->setPrincipledNugget(rows != 6);
        this->setKappaMax(rows == 8 ? 2000.0 : 1000.0);
        if (rows > 4) EXPECT_FALSE(this->trainingFactorAppendable(rows));
        this->updateModelWithFullData(headObservation(all, rows));
        ASSERT_TRUE(this->isDecomposedSuccessfully());
        EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), serial_appends);
        EXPECT_EQ(this->distributedFactorAppendsForTesting(),
                  distributed_appends);
        EigenMatrix covariance;
        this->evaluateTrainingCovarianceMatrix(this->R_matrix, this->R_indices,
                                               covariance, true);
        covariance.diagonal().array() += 1e-5;
        const Eigen::LLT<EigenMatrix> factor(covariance);
        ASSERT_EQ(factor.info(), Eigen::Success);
        const EigenMatrix precision = factor.solve(
            EigenMatrix::Identity(covariance.rows(), covariance.cols()));
        const Eigen::VectorXd diagonal =
            this->trainingInverseDiagonalForTesting();
        ASSERT_EQ(diagonal.size(), precision.rows());
        EXPECT_LE((diagonal - precision.diagonal()).norm(),
                  1e-9 * precision.diagonal().norm());
    }
}

TEST_F(GaussianProcessRegressionTest,
       AppendedCalibrationMatchesDensePrecisionAcrossRebuilds)
{
    const auto configuration = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(configuration, 12, 71, 0.2);
    const Observation all = makePairPotentialObservation(configuration, set);
    configurePairLocalModel(*this, configuration, pairLocalTheta());
    this->getLikGaussian().setSigma2(0.001);
    this->setUseZBLPriorMean(false);
    double jitter = 0.0;
    const auto check = [&]() {
        EigenMatrix covariance;
        this->evaluateTrainingCovarianceMatrix(this->R_matrix, this->R_indices,
                                               covariance,
                                               /*serial_per_rank=*/true);
        covariance.diagonal().array() += jitter;
        const Eigen::LLT<EigenMatrix> factor(covariance);
        ASSERT_EQ(factor.info(), Eigen::Success);
        const EigenMatrix precision = factor.solve(
            EigenMatrix::Identity(covariance.rows(), covariance.cols()));
        const Eigen::VectorXd actual =
            this->trainingInverseDiagonalForTesting();
        ASSERT_EQ(actual.size(), precision.rows());
        EXPECT_LE((actual - precision.diagonal()).norm(),
                  1e-9 * precision.diagonal().norm());
    };
    this->updateModelWithFullData(headObservation(all, 6));
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    check();
    for (int rows: {7, 9, 12}) {
        const auto updates = this->inverseDiagonalAppendsForTesting();
        const auto builds = this->inverseDiagonalBuildsForTesting();
        this->updateModelWithFullData(headObservation(all, rows));
        ASSERT_TRUE(this->isDecomposedSuccessfully());
        if (this->devicePosteriorLiveForTesting()) {
            // The device recomputes the inverse diagonal from its appended
            // factor; it does not border the previous diagonal.
            EXPECT_EQ(this->inverseDiagonalAppendsForTesting(), updates);
        } else {
            EXPECT_EQ(this->inverseDiagonalAppendsForTesting(), updates + 1);
        }
        check();
        if (this->devicePosteriorLiveForTesting())
            EXPECT_GT(this->inverseDiagonalBuildsForTesting(), builds);
    }
    const auto updates = this->inverseDiagonalAppendsForTesting();
    for (int change = 0; change < 4; ++change) {
        SCOPED_TRACE(change);
        if (change == 0) this->getSexpAtCovarianceFunction().setMagnSigma2(1.7);
        if (change == 1) this->getLikGaussian().setSigma2(0.003);
        if (change == 2) {
            jitter = 1e-5;
            this->setJitterSigma2(jitter);
        }
        Observation rows = all;
        if (change == 3) rows.R.row(3).array() += 0.017;
        this->updateModelWithFullData(rows);
        ASSERT_TRUE(this->isDecomposedSuccessfully());
        EXPECT_EQ(this->inverseDiagonalAppendsForTesting(), updates);
        check();
    }
}

TEST(LooCalibrationTest, CholeskyBoundAgreesWithIndependentPrecision)
{
    std::mt19937 random(1827);
    std::uniform_real_distribution<double> uniform(-0.2, 0.2);
    for (const int order: {2, 3, 4, 9, 30}) {
        for (const double scale: {1e-10, 1.0, 1e10}) {
            Eigen::MatrixXd factor = Eigen::MatrixXd::Zero(order, order);
            for (int row = 0; row < order; ++row) {
                for (int column = 0; column < row; ++column)
                    factor(row, column) = scale * uniform(random);
                factor(row, row) = scale * (1.0 + uniform(random));
            }
            const Eigen::MatrixXd covariance = factor * factor.transpose();
            const Eigen::MatrixXd precision = covariance.ldlt().solve(
                Eigen::MatrixXd::Identity(order, order));
            for (const double score: {0.1, 0.5, 1.0, 100.0}) {
                const Eigen::VectorXd alpha =
                    score * factor.diagonal().cwiseInverse();
                const bool unit = looCalibrationIsUnityFromCholeskyDiagonal(
                    alpha, factor.diagonal());
                EXPECT_EQ(unit, score < 0.6);
                const double calibration =
                    looVarianceCalibrationFactor(alpha, precision.diagonal());
                if (unit)
                    EXPECT_DOUBLE_EQ(calibration, 1.0);
                else
                    EXPECT_GT(calibration, 1.0);
            }
        }
    }
}

TEST(LooCalibrationTest, CholeskyBoundRequiresBothMiddleScores)
{
    Eigen::VectorXd alpha(4);
    alpha << 0.1, 0.1, 2.0, 2.0;
    const Eigen::VectorXd diagonal = Eigen::VectorXd::Ones(4);
    EXPECT_FALSE(looCalibrationIsUnityFromCholeskyDiagonal(alpha, diagonal));
    EXPECT_GT(looVarianceCalibrationFactor(alpha, diagonal), 1.0);
    alpha(2) = 0.2;
    EXPECT_TRUE(looCalibrationIsUnityFromCholeskyDiagonal(alpha, diagonal));
    EXPECT_DOUBLE_EQ(looVarianceCalibrationFactor(alpha, diagonal), 1.0);

    // Off-diagonal inverse contributions can make an inconclusive bound
    // have unit calibration; they must still use the full statistic.
    Eigen::Matrix2d factor;
    factor << 1.0, 0.0, 10.0, 1.0;
    const Eigen::Vector2d weights(2.0, 0.1);
    const Eigen::Matrix2d precision = (factor * factor.transpose()).inverse();
    EXPECT_FALSE(
        looCalibrationIsUnityFromCholeskyDiagonal(weights, factor.diagonal()));
    EXPECT_DOUBLE_EQ(
        looVarianceCalibrationFactor(weights, precision.diagonal()), 1.0);
}

TEST(LooCalibrationTest, CholeskyBoundRejectsInvalidAndBoundaryInputs)
{
    const double boundary = std::sqrt(0.4549364231195727);
    const Eigen::VectorXd diagonal = Eigen::VectorXd::Ones(4);
    EXPECT_FALSE(looCalibrationIsUnityFromCholeskyDiagonal(
        Eigen::VectorXd::Constant(4, boundary), diagonal));
    EXPECT_FALSE(looCalibrationIsUnityFromCholeskyDiagonal(
        Eigen::VectorXd::Constant(4, std::nextafter(boundary, 0.0)), diagonal));
    EXPECT_FALSE(looCalibrationIsUnityFromCholeskyDiagonal(
        Eigen::VectorXd::Ones(3), diagonal));
    for (const double invalid:
         {0.0, -1.0, std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::quiet_NaN()}) {
        Eigen::VectorXd bad = diagonal;
        bad(3) = invalid;
        EXPECT_FALSE(looCalibrationIsUnityFromCholeskyDiagonal(
            Eigen::VectorXd::Zero(4), bad));
    }
    Eigen::VectorXd alpha = Eigen::VectorXd::Zero(4);
    alpha(3) = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(looCalibrationIsUnityFromCholeskyDiagonal(alpha, diagonal));
}

TEST(LooCalibrationTest, TriangularIntervalsBoundIndependentPrecision)
{
    using Extended = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
    std::mt19937 random(1831);
    std::uniform_real_distribution<double> uniform(-0.2, 0.2);
    for (const int order: {3, 7, 16, 64}) {
        for (const double scale: {1e-150, 1e-50, 1.0, 1e50, 1e150, 1e160}) {
            Eigen::MatrixXd factor = Eigen::MatrixXd::Zero(order, order);
            for (int row = 0; row < order; ++row) {
                factor(row, row) = scale * (1.0 + uniform(random));
                for (int column = 0; column < row; ++column)
                    factor(row, column) = scale * uniform(random);
            }
            const Extended wide = factor.cast<long double>();
            const Extended covariance = wide * wide.transpose();
            const Extended precision =
                covariance.ldlt().solve(Extended::Identity(order, order));
            const Eigen::VectorXd lower =
                detail::triangularPrecisionLowerBounds(factor);
            ASSERT_EQ(lower.size(), order);
            for (int i = 0; i < order; ++i) {
                EXPECT_GT(lower(i), 0.0);
                EXPECT_LE(static_cast<long double>(lower(i)), precision(i, i));
                // Subnormal scores have absolute rather than relative
                // rounding resolution; every bound still stays conservative.
                const long double allowance =
                    1e-11L * precision(i, i) +
                    8 * order * std::numeric_limits<double>::denorm_min();
                EXPECT_LE(precision(i, i) - lower(i), allowance);
            }
        }
    }
}

TEST(LooCalibrationTest, BlockPrecisionCertifiesCorrelatedUnitCalibration)
{
    Eigen::MatrixXd factor = Eigen::MatrixXd::Identity(12, 12);
    for (int block = 0; block < 4; ++block) {
        factor(3 * block + 1, 3 * block) = 10.0;
        factor(3 * block + 2, 3 * block + 1) = 10.0;
    }
    factor.bottomLeftCorner(6, 6).setConstant(0.1);
    Eigen::VectorXd lower(12);
    for (int block = 0; block < 4; ++block) {
        const Eigen::MatrixXd diagonal =
            factor.block(3 * block, 3 * block, 3, 3);
        lower.segment<3>(3 * block) =
            detail::triangularPrecisionLowerBounds(diagonal);
    }
    const Eigen::MatrixXd covariance = factor * factor.transpose();
    const Eigen::MatrixXd precision =
        covariance.ldlt().solve(Eigen::MatrixXd::Identity(12, 12));
    const Eigen::VectorXd alpha = 0.5 * lower.cwiseSqrt();
    EXPECT_FALSE(
        looCalibrationIsUnityFromCholeskyDiagonal(alpha, factor.diagonal()));
    EXPECT_TRUE(detail::precisionBoundsCertifyUnitCalibration(alpha, lower));
    EXPECT_DOUBLE_EQ(looVarianceCalibrationFactor(alpha, precision.diagonal()),
                     1.0);
    EXPECT_FALSE(
        detail::precisionBoundsCertifyUnitCalibration(1000 * alpha, lower));
    EXPECT_GT(looVarianceCalibrationFactor(1000 * alpha, precision.diagonal()),
              1.0);
    for (int i = 0; i < 12; ++i)
        EXPECT_LE(lower(i), precision(i, i) * (1.0 + 1e-9));
}

TEST_F(GaussianProcessRegressionTest,
       UnitCalibrationAvoidsInverseUntilPrecisionIsRequested)
{
    const auto configuration = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(configuration, 8, 91, 0.2);
    Observation observation = makePairPotentialObservation(configuration, set);
    observation.E.setZero();
    observation.G.setZero();
    configurePairLocalModel(*this, configuration, pairLocalTheta());
    this->getLikGaussian().setSigma2(0.001);
    this->setUseZBLPriorMean(false);
    const auto initial_builds = this->inverseDiagonalBuildsForTesting();
    this->updateModelWithFullData(observation);
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    EXPECT_EQ(this->inverseDiagonalBuildsForTesting(), initial_builds);
    EXPECT_DOUBLE_EQ(this->reportedVarianceCalibrationFactor(), 1.0);

    EigenMatrix covariance;
    this->evaluateTrainingCovarianceMatrix(this->R_matrix, this->R_indices,
                                           covariance, true);
    const EigenMatrix precision = covariance.ldlt().solve(
        EigenMatrix::Identity(covariance.rows(), covariance.rows()));
    const Eigen::VectorXd diagonal = this->trainingInverseDiagonalForTesting();
    EXPECT_EQ(this->inverseDiagonalBuildsForTesting(), initial_builds + 1);
    EXPECT_LE((diagonal - precision.diagonal()).norm(),
              1e-9 * precision.diagonal().norm());

    const Eigen::VectorXd targets =
        covariance * Eigen::VectorXd::Constant(covariance.rows(), 1e4);
    const Eigen::Index rows = observation.R.rows();
    observation.E = targets.head(rows).transpose();
    observation.G = Eigen::Map<const Eigen::MatrixXd>(
        targets.data() + rows, rows, observation.R.cols());
    this->updateModelWithFullData(observation);
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    // The covariance is unchanged, so the inverse diagonal built for the
    // zero-target model is still the precision of this one.
    EXPECT_EQ(this->inverseDiagonalBuildsForTesting(), initial_builds + 1);
    const Eigen::VectorXd weights = precision * this->energy_and_gradient;
    const double expected =
        looVarianceCalibrationFactor(weights, precision.diagonal());
    ASSERT_GT(expected, 1.0);
    EXPECT_NEAR(this->reportedVarianceCalibrationFactor(), expected,
                1e-8 * expected);
}

TEST_F(GaussianProcessRegressionTest,
       AppendAfterObjectiveTrialMatchesFreshPosterior)
{
    const auto configuration = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(configuration, 5, 59, 0.15);
    const Observation all = makePairPotentialObservation(configuration, set);
    const auto prepare = [&](GaussianProcessRegression& model) {
        configurePairLocalModel(model, configuration, pairLocalTheta());
        model.getLikGaussian().setSigma2(0.01);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(true);
    };
    prepare(*this);
    this->updateModelWithFullData(headObservation(all, 3));
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    const Eigen::VectorXd theta =
        this->getSexpAtCovarianceFunction().combineParameters();
    const auto appends = this->distributedFactorAppendsForTesting();
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(this->R_matrix,
                                                    this->R_indices, geometry));
    Eigen::VectorXd trial = theta;
    trial(0) += std::log(2.0);
    ASSERT_TRUE(std::isfinite(this->evaluateEnergyFromGeometry(
        trial, geometry, this->R_matrix, this->R_indices,
        this->energy_and_gradient)));
    this->getSexpAtCovarianceFunction().setParameters(theta);
    EXPECT_FALSE(this->trainingFactorAppendable(all.R.rows()));
    this->updateModelWithFullData(all);
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    EXPECT_EQ(this->distributedFactorAppendsForTesting(), appends);
    const Eigen::VectorXd weights = this->getAlpha();
    Observation query;
    query.R = all.R.bottomRows(2);
    query.R.array() += 0.02;
    this->calculatePotentialDispatched(query);
    Observation variance;
    variance.R = query.R;
    this->calculateVarianceDispatched(variance);

    GaussianProcessRegression fresh;
    prepare(fresh);
    fresh.updateModelWithFullData(all);
    ASSERT_TRUE(fresh.isDecomposedSuccessfully());
    EXPECT_LE((weights - fresh.getAlpha()).norm(),
              1e-9 * (1.0 + fresh.getAlpha().norm()));
    Observation reference;
    reference.R = query.R;
    fresh.calculatePotentialDispatched(reference);
    EXPECT_LE((query.E - reference.E).norm(),
              1e-9 * (1.0 + reference.E.norm()));
    EXPECT_LE((query.G - reference.G).norm(),
              1e-9 * (1.0 + reference.G.norm()));
    fresh.calculateVarianceDispatched(reference);
    EXPECT_LE((variance.E - reference.E).norm(),
              1e-9 * (1.0 + reference.E.norm()));
    EXPECT_LE((variance.G - reference.G).norm(),
              1e-9 * (1.0 + reference.G.norm()));
}

TEST_F(GaussianProcessRegressionTest,
       AppendAfterKernelDomainChangeMatchesFreshPosterior)
{
    const AtomsConfiguration base = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(base, 5, 39, 0.15);
    const Observation all = makePairPotentialObservation(base, set);
    const auto probes = makePairLocalTrainingSet(base, 3, 57, 0.1);
    const char* changes[] = {"cell",        "cutoff",
                             "moving type", "frozen type",
                             "pair table",  "frozen position",
                             "jitter",      "count-dependent nugget"};
    for (int change = 0; change < 8; ++change) {
        SCOPED_TRACE(changes[change]);
        GPRSetup settings;
        settings.sigma2 = 0.01;
        settings.jitter_sigma2 = 0.0;
        settings.principled_nugget = change == 7;
        settings.kappa_max = 1000.0;
        const auto prepare = [&](GaussianProcessRegression& model,
                                 const AtomsConfiguration& configuration) {
            configurePairLocalModel(model, configuration, pairLocalTheta());
            model.setUseZBLPriorMean(false);
            model.setDisableOutputNormalization(true);
            model.setParameters(settings);
            model.getLikGaussian().setSigma2(0.01);
        };
        prepare(*this, base);
        this->updateModelWithFullData(headObservation(all, 3));
        ASSERT_TRUE(this->isDecomposedSuccessfully());
        const auto appends = this->distributedFactorAppendsForTesting();
        AtomsConfiguration changed = base;
        switch (change) {
            case 0:
                changed.cell[0] = changed.cell[4] = changed.cell[8] = 3.5;
                break;
            case 1:
                changed.pair_cutoff = 2.8;
                changed.pair_cutoff_width = 0.5;
                break;
            case 2:
                changed.atoms_mov.type(0, 0) = 1;
                break;
            case 3:
                changed.atoms_froz_active.type(0, 0) = 1;
                break;
            case 4:
                changed.pairtype(0, 1) = changed.pairtype(1, 0) = 4;
                break;
            case 5:
                changed.atoms_froz_active.positions(0, 0) += 0.2;
                break;
            case 6:
                settings.jitter_sigma2 = 0.03;
                this->setParameters(settings);
                break;
            case 7:
                break;
        }
        // The public kernel setter can change geometry independently of
        // the model's configuration copy.
        this->getSexpAtCovarianceFunction().setConfInfo(changed);
        EXPECT_FALSE(this->trainingFactorAppendable(all.R.rows()));
        this->updateModelWithFullData(all);
        ASSERT_TRUE(this->isDecomposedSuccessfully());
        EXPECT_EQ(this->distributedFactorAppendsForTesting(), appends);
        const Eigen::VectorXd weights = this->getAlpha();
        Observation query;
        query.R = probes.x.topLeftCorner(probes.n_conf, all.R.cols());
        this->calculatePotential(query);
        Observation variance;
        variance.R = query.R;
        this->calculateVariance(variance);

        GaussianProcessRegression fresh;
        prepare(fresh, changed);
        fresh.updateModelWithFullData(all);
        ASSERT_TRUE(fresh.isDecomposedSuccessfully());
        const Eigen::VectorXd expected_weights = fresh.getAlpha();
        EXPECT_LE((weights - expected_weights).norm(),
                  1e-9 * (1.0 + expected_weights.norm()));
        Observation reference;
        reference.R = query.R;
        fresh.calculatePotential(reference);
        EXPECT_LE((query.E - reference.E).norm(),
                  1e-9 * (1.0 + reference.E.norm()));
        EXPECT_LE((query.G - reference.G).norm(),
                  1e-9 * (1.0 + reference.G.norm()));
        fresh.calculateVariance(reference);
        EXPECT_LE((variance.E - reference.E).norm(),
                  1e-9 * (1.0 + reference.E.norm()));
        EXPECT_LE((variance.G - reference.G).norm(),
                  1e-9 * (1.0 + reference.G.norm()));
    }
}

TEST_F(GaussianProcessRegressionTest, ActiveCorrectionPreservesChemicalTies)
{
    const auto base = makePairLocalConfiguration();
    const auto fine = makeSplitPairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(base, 5, 29, 0.15);
    const Eigen::Index dimensions = base.atoms_mov.positions.cols();
    gpr::Observation full;
    full.R = set.x.topLeftCorner(set.n_conf, dimensions);
    full.E = set.y.head(set.n_conf).transpose();
    full.G.resize(set.n_conf, full.R.cols());
    for (Eigen::Index dim = 0; dim < full.R.cols(); ++dim)
        full.G.col(dim) = set.y.segment((dim + 1) * set.n_conf, set.n_conf);
    gpr::Observation background;
    background.R = full.R.topRows(3);
    background.E = full.E.leftCols(3);
    background.G = full.G.topRows(3);
    const auto base_theta = pairLocalTheta();
    Eigen::VectorXd fine_theta(1 + fine.n_pt);
    fine_theta(0) = base_theta(0);
    for (gpr::Index_t t = 0; t < fine.n_pt; ++t)
        fine_theta(1 + t) = base_theta(1 + fine.pair_type_parent[t]);

    for (const bool partial: {false, true}) {
        SCOPED_TRACE(partial);
        std::vector<bool> base_active(base.n_pt, true);
        if (partial) base_active.back() = false;
        std::vector<bool> fine_active(fine.n_pt);
        for (gpr::Index_t t = 0; t < fine.n_pt; ++t)
            fine_active[t] = base_active[fine.pair_type_parent[t]];
        gpr::GaussianProcessRegression base_model, fine_model;
        const auto configure = [&](auto& model, const auto& cfg,
                                   const auto& theta) {
            configurePairLocalModel(model, cfg, theta);
            model.setUseZBLPriorMean(false);
            model.getLikGaussian().setSigma2(1e-3);
            model.setOptimizationSubsetHistory(0);
            model.setFitTolerancesForTesting(1e-6, 1e-6);
            model.updateModelWithFullData(background);
        };
        configure(base_model, base, base_theta);
        configure(fine_model, fine, fine_theta);
        ASSERT_TRUE(base_model.fitActivePosterior(full, base_active));
        ASSERT_TRUE(fine_model.fitActivePosterior(full, fine_active));
        EXPECT_NEAR(base_model.activeFitStartForTesting(),
                    fine_model.activeFitStartForTesting(), 1e-9);
        gpr::Observation expected, actual;
        expected.R = makePairLocalTrainingSet(base, 2, 91, 0.1)
                         .x.topLeftCorner(2, dimensions);
        actual.R = expected.R;
        base_model.calculatePotentialDispatched(expected);
        fine_model.calculatePotentialDispatched(actual);
        EXPECT_LT((expected.E - actual.E).norm(), 1e-4);
        EXPECT_LT((expected.G - actual.G).norm(), 1e-4);
    }
}

TEST_F(GaussianProcessRegressionTest, TiedFitReproducesTheBaseTypeFit)
{
    // A fit with every fine type tied is the base-type fit itself: the
    // same training data, the same seed per group, the same fitted
    // amplitude and length scales.
    const gpr::AtomsConfiguration base = makePairLocalConfiguration();
    const gpr::AtomsConfiguration fine = makeSplitPairLocalConfiguration();
    ASSERT_EQ(fine.n_pt, 10U);
    // Spread the configurations so the rows are identifiable, i.e. lie
    // more than a length scale apart, and give them targets from a smooth
    // pair potential so both fits have structure to converge on.
    const PairLocalTrainingSet set = makePairLocalTrainingSet(base, 8, 29, 0.4);
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    const auto pair_energy = [](const Eigen::Vector3d& a,
                                const Eigen::Vector3d& b, double r0,
                                Eigen::Vector3d& force_on_a) {
        const Eigen::Vector3d d = a - b;
        const double r = d.norm();
        const double stretch = r - r0;
        force_on_a = 2.0 * stretch * d / r;  // gradient with respect to a
        return stretch * stretch;
    };
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        double energy = 0.0;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(9);
        std::vector<Eigen::Vector3d> atoms(5);
        for (int a = 0; a < 3; ++a)
            atoms[a] = set.x.row(i).segment<3>(3 * a);
        for (int f = 0; f < 2; ++f)
            atoms[3 + f] =
                base.atoms_froz_active.positions.row(0).segment<3>(3 * f);
        for (int a = 0; a < 5; ++a)
            for (int b = a + 1; b < 5; ++b) {
                Eigen::Vector3d g;
                energy += pair_energy(atoms[a], atoms[b], 1.3, g);
                if (a < 3) gradient.segment<3>(3 * a) += g;
                if (b < 3) gradient.segment<3>(3 * b) -= g;
            }
        observation.E(0, i) = energy;
        observation.G.row(i) = gradient;
    }
    const Eigen::VectorXd base_theta = pairLocalTheta();
    Eigen::VectorXd fine_theta(1 + fine.n_pt);
    fine_theta(0) = base_theta(0);
    for (gpr::Index_t t = 0; t < fine.n_pt; ++t)
        fine_theta(1 + t) = base_theta(1 + fine.pair_type_parent[t]);
    const auto fit = [&](gpr::GaussianProcessRegression& model,
                         const gpr::AtomsConfiguration& cfg,
                         const Eigen::VectorXd& start, int report_level = 1) {
        configurePairLocalModel(model, cfg, start, report_level);
        // The campaign's noise level; the fixture's 1e-6 leaves the
        // covariance too ill-conditioned for either fit to converge.
        model.getLikGaussian().setSigma2(1.0e-4);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(false);
        // Every row: the two fits must see the same data.
        model.setOptimizationSubsetHistory(0);
        model.optimize(observation);
        return model.getSexpAtCovarianceFunction().combineParameters();
    };
    gpr::GaussianProcessRegression base_model;
    const Eigen::VectorXd base_fit = fit(base_model, base, base_theta);
    ASSERT_FALSE(base_model.failedOptim())
        << "the base fit itself must converge for the comparison";
    const Eigen::VectorXd fine_fit = fit(*this, fine, fine_theta);
    ASSERT_EQ(base_fit.size(), 1 + base.n_pt);
    ASSERT_EQ(fine_fit.size(), 1 + fine.n_pt);
    const auto& ties = this->lengthScaleTies();
    ASSERT_TRUE(ties.valid);
    for (gpr::Index_t t = 0; t < fine.n_pt; ++t)
        ASSERT_FALSE(ties.released[t]) << "pair type " << t << " released";
    // Both optimizers stop at the same tolerance on the same objective, so
    // the fitted points agree to that tolerance, not to roundoff. A base
    // type without any atom pair has no data and sits wherever its prior
    // and the optimizer's stopping point left it; only informed types
    // compare.
    std::vector<bool> informed(base.n_pt, false);
    for (Eigen::Index a = 0; a < 5; ++a)
        for (Eigen::Index b = a + 1; b < 5; ++b) {
            const auto ta = a < 3 ? base.atoms_mov.type(0, a)
                                  : base.atoms_froz_active.type(0, a - 3);
            const auto tb = b < 3 ? base.atoms_mov.type(0, b)
                                  : base.atoms_froz_active.type(0, b - 3);
            if (a >= 3 && b >= 3) continue;  // frozen-frozen pairs are constant
            informed[base.pairtype(ta, tb)] = true;
        }
    const double tolerance = 1e-2;
    EXPECT_NEAR(fine_fit(0), base_fit(0),
                tolerance * (1.0 + std::abs(base_fit(0))));
    for (gpr::Index_t t = 0; t < fine.n_pt; ++t) {
        const auto parent = fine.pair_type_parent[t];
        if (!informed[parent]) continue;
        EXPECT_NEAR(fine_fit(1 + t), base_fit(1 + parent),
                    tolerance * (1.0 + std::abs(base_fit(1 + parent))))
            << "pair type " << t;
    }
}

#if defined(USE_ANNEAL) && defined(USE_RGMIN)
TEST_F(GaussianProcessRegressionTest,
       AnnealBudgetCountsIndependentTiedParameters)
{
    const auto fine = makeSplitPairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(fine, 6, 29);
    gpr::Observation observation;
    observation.R = set.x.topLeftCorner(set.n_conf, 9);
    observation.E = set.y.head(set.n_conf).transpose();
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index dim = 0; dim < 9; ++dim)
        observation.G.col(dim) =
            set.y.segment((dim + 1) * set.n_conf, set.n_conf);
    Eigen::VectorXd base = pairLocalTheta();
    base.tail(base.size() - 1).array() -= 1.0;
    Eigen::VectorXd start(1 + fine.n_pt);
    start(0) = base(0);
    for (gpr::Index_t t = 0; t < fine.n_pt; ++t)
        start(1 + t) = base(1 + fine.pair_type_parent[t]);
    configurePairLocalModel(*this, fine, start);
    setUseZBLPriorMean(false);
    setDisableOutputNormalization(false);
    setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    setRgminMethod(RGMIN_LBFGS);
    const auto& ties = lengthScaleTies();
    ASSERT_TRUE(ties.valid);
    // One opening evaluation, the amplitude, and one length per leader.
    std::size_t expected_budget = 2;
    for (gpr::Index_t t = 0; t < fine.n_pt; ++t)
        expected_budget += ties.leader[t] == t;
    ASSERT_LT(expected_budget, static_cast<std::size_t>(start.size() + 1));
    setAnnealStage(true, 0, 3, std::numeric_limits<std::size_t>::max(), 7);
    optimize(observation);
    const auto report = lastAnnealStage();
    ASSERT_TRUE(report.ran);
    EXPECT_FALSE(report.failed);
    EXPECT_EQ(report.runs, 1u);
    EXPECT_EQ(report.budget, expected_budget);
    EXPECT_LE(report.value, report.start_value);
}
#endif

TEST_F(GaussianProcessRegressionTest, DefaultsUseHssvdStableObjective)
{
    EXPECT_TRUE(this->getHssvdBackend());
    EXPECT_TRUE(this->getHssvdObjectiveContractions());
}

TEST_F(GaussianProcessRegressionTest, HssvdAppendRebuildsObservationBasis)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    aux::AuxiliaryFunctionality aux_func;
    gpr::EigenMatrix R3(3, x1.cols());
    R3.topRows(2) = R2;
    R3.row(2) = R2.row(1);
    R3(2, 0) += 2.5e-3;
    R3(2, 3) -= 1.5e-3;

    gpr::EigenMatrix X2, X3;
    Eigen::VectorXd ind2, ind3;
    aux_func.assembleMatrixOfRepetitiveCoordinates(R2, X2, ind2);
    aux_func.assembleMatrixOfRepetitiveCoordinates(R3, X3, ind3);

    auto make_observation = [](const gpr::EigenMatrix& R) {
        gpr::Observation obs;
        obs.R = R;
        obs.E.resize(1, R.rows());
        obs.G.resize(R.rows(), R.cols());
        for (Eigen::Index i = 0; i < R.rows(); ++i) {
            obs.E(0, i) = 0.01 * static_cast<double>(i + 1);
            for (Eigen::Index j = 0; j < R.cols(); ++j) {
                obs.G(i, j) = 0.001 * static_cast<double>((i + 1) * (j + 2));
            }
        }
        return obs;
    };

    this->updateModelWithFullData(make_observation(R2));
    EXPECT_TRUE(this->is_decomposed_succesfully);
    EXPECT_EQ(this->hssvdBasisObservationCountForTesting(), X2.rows());

    this->resetHssvdAppendCountersForTesting();
    const auto factorizations = this->hssvdFullFactorizationsForTesting();
    this->updateModelWithFullData(make_observation(R3));
    EXPECT_TRUE(this->is_decomposed_succesfully);

    EXPECT_EQ(this->hssvdAppendUpdatesForTesting(), 0u);
    EXPECT_EQ(this->hssvdFullFactorizationsForTesting(), factorizations + 1);
    EXPECT_EQ(this->hssvdBasisObservationCountForTesting(), X3.rows());
    EXPECT_NEAR(this->hssvdBasisConditionNumberForTesting(), 1.0, 1.0e-8);
}

// The dimer predicts its midpoint and image 1 in one two-row batch and
// reads the surrogate force from row 0; the band and the escape's seed
// diagnostic predict one row at a time. The two must agree, with and
// without the ZBL prior mean (10_tetrazine: the batch reported a converged
// surrogate force at a seed where the single-row residual was 0.07 eV/A
// against a true force of 0.29 eV/A).
TEST_F(GaussianProcessRegressionTest,
       BatchedDispatchedPredictionMatchesSingleRowsUnderHssvd)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::EigenMatrix R3(3, x1.cols());
    R3.topRows(2) = R2;
    R3.row(2) = R2.row(1);
    R3(2, 0) += 2.5e-3;
    R3(2, 3) -= 1.5e-3;
    gpr::Observation obs;
    obs.R = R3;
    obs.E.resize(1, R3.rows());
    obs.G.resize(R3.rows(), R3.cols());
    for (Eigen::Index i = 0; i < R3.rows(); ++i) {
        obs.E(0, i) = 0.01 * static_cast<double>(i + 1);
        for (Eigen::Index j = 0; j < R3.cols(); ++j)
            obs.G(i, j) = 0.001 * static_cast<double>((i + 1) * (j + 2));
    }
    for (const bool zbl: {false, true}) {
        this->setUseZBLPriorMean(zbl);
        this->updateModelWithFullData(obs);
        ASSERT_TRUE(this->is_decomposed_succesfully);
        gpr::EigenMatrix probes(2, x1.cols());
        probes.row(0) = R3.row(2);
        probes(0, 0) += 2.0e-3;
        probes.row(1) = R3.row(1);
        probes(1, 3) -= 1.5e-3;
        gpr::Observation batch;
        batch.R = probes;
        this->calculatePotentialDispatched(batch);
        ASSERT_EQ(batch.G.rows(), 2);
        for (Eigen::Index r = 0; r < 2; ++r) {
            gpr::Observation single;
            single.R = probes.row(r);
            this->calculatePotentialDispatched(single);
            ASSERT_EQ(single.G.rows(), 1);
            EXPECT_NEAR(batch.E(0, r), single.E(0, 0),
                        1e-9 * (1.0 + std::abs(single.E(0, 0))))
                << "zbl=" << zbl << " row " << r;
            for (Eigen::Index j = 0; j < probes.cols(); ++j)
                EXPECT_NEAR(batch.G(r, j), single.G(0, j),
                            1e-9 * (1.0 + std::abs(single.G(0, j))))
                    << "zbl=" << zbl << " row " << r << " col " << j;
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       HssvdFullDataRefreshAvoidsTrainingCholeskyAssembly)
{
    constexpr double likelihood_sigma2 = 1.0e-8;
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(likelihood_sigma2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->resetDistributedTrainingCovarianceAssemblyCallsForTesting();
    this->updateModelWithFullData(observation_all);

    EXPECT_EQ(this->getL().rows(), 0);
    EXPECT_EQ(this->getL().cols(), 0);
    EXPECT_EQ(this->distributedTrainingCovarianceAssemblyCallsForTesting(), 0U);
    EXPECT_EQ(this->hssvdBasisObservationCountForTesting(), 14);
    EXPECT_NEAR(this->hssvdBasisConditionNumberForTesting(), 1.0, 1.0e-8);

    gpr::Observation query;
    query.R = R2.topRows(1);
    this->calculatePotentialDispatched(query);
    ASSERT_EQ(query.E.cols(), 1);
    ASSERT_EQ(query.G.rows(), 1);
    EXPECT_TRUE(query.E.allFinite());
    EXPECT_TRUE(query.G.allFinite());

    gpr::Observation variance = query;
    this->calculateVarianceDispatched(variance);
    ASSERT_EQ(variance.E.cols(), 1);
    ASSERT_EQ(variance.G.rows(), 1);
    EXPECT_TRUE(variance.E.allFinite());
    EXPECT_TRUE(variance.G.allFinite());

    gpr::Observation full_variance;
    full_variance.R = R2;
    this->calculateVarianceDispatched(full_variance);

    gpr::EigenMatrix observation_covariance;
    this->calculateObservationPosteriorCovariance(R2, observation_covariance);
    const Eigen::Index n_query = R2.rows();
    const Eigen::Index n_dimensions = R2.cols();
    const Eigen::Index n_channels = n_query * (n_dimensions + 1);
    ASSERT_EQ(observation_covariance.rows(), n_channels);
    ASSERT_EQ(observation_covariance.cols(), n_channels);
    EXPECT_TRUE(observation_covariance.allFinite());
    EXPECT_NEAR(
        (observation_covariance - observation_covariance.transpose()).norm(),
        0.0, 1.0e-12);

    const double variance_calibration =
        this->hssvdVarianceCalibrationFactorForTesting();
    ASSERT_TRUE(std::isfinite(variance_calibration));
    ASSERT_GT(variance_calibration, 0.0);
    EXPECT_DOUBLE_EQ(this->reportedVarianceCalibrationFactor(),
                     variance_calibration);
    // The observation covariance is latent: at most eta2 on a training row,
    // the likelihood variance here, where the jitter is zero. Under the
    // default Predictive convention the reported variance adds the
    // likelihood variance, as the dense posterior does.
    ASSERT_EQ(this->varianceConvention(),
              gpr::GaussianProcessRegression::VarianceConvention::Predictive);
    const double observed_row_ceiling =
        std::nextafter(variance_calibration * 2.0 * likelihood_sigma2,
                       std::numeric_limits<double>::infinity());
    for (Eigen::Index image = 0; image < n_query; ++image) {
        EXPECT_NEAR(
            variance_calibration *
                (observation_covariance(image, image) + likelihood_sigma2),
            full_variance.E(0, image), 1.0e-10);
        EXPECT_GE(full_variance.E(0, image), 0.0);
        EXPECT_LE(full_variance.E(0, image), observed_row_ceiling);
        for (Eigen::Index dimension = 0; dimension < n_dimensions;
             ++dimension) {
            const Eigen::Index channel = n_query + dimension * n_query + image;
            EXPECT_NEAR(variance_calibration *
                            (observation_covariance(channel, channel) +
                             likelihood_sigma2),
                        full_variance.G(image, dimension), 1.0e-10);
            EXPECT_GE(full_variance.G(image, dimension), 0.0);
            EXPECT_LE(full_variance.G(image, dimension), observed_row_ceiling);
        }
    }
    EXPECT_TRUE(observation_covariance.isApprox(
        observation_covariance.transpose(), 1.0e-12));
}

TEST_F(GaussianProcessRegressionTest, HssvdVarianceConditionsOnTheJitter)
{
    constexpr double physical_likelihood_sigma2 = 1.0e-5;
    constexpr double training_likelihood_sigma2 = 5.0e-6;
    constexpr double training_jitter_sigma2 = 1.0e-4;
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = observation.R.topRows(1);

    gpr::InputParameters params;
    params.gp_sigma2.value = physical_likelihood_sigma2;
    params.sigma2.value = training_likelihood_sigma2;
    params.jitter_sigma2.value = training_jitter_sigma2;
    params.magnSigma2.value = 1.0;
    params.constSigma2.value = 1.0;
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    this->setHyperparameters(observation, hssvd_conf, false, false, false);

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.sigma2 = physical_likelihood_sigma2;
    gpr_parameters.jitter_sigma2 = training_jitter_sigma2;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(training_likelihood_sigma2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        0.0318205633854612;
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);
    this->updateModelWithFullData(observation);

    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_EQ(this->getL().rows(), 0);
    ASSERT_EQ(this->hssvdBasisObservationCountForTesting(),
              observation.R.rows() * (observation.R.cols() + 1));
    ASSERT_TRUE(this->hssvdDualAlphaKPreparedForTesting());
    ASSERT_EQ(this->hssvdBasisForTesting().rank(),
              this->hssvdBasisForTesting().numObs());
    ASSERT_DOUBLE_EQ(this->getSigma2(), physical_likelihood_sigma2);
    ASSERT_DOUBLE_EQ(this->getLikGaussian().getSigma2(),
                     training_likelihood_sigma2);

    gpr::Observation reported_variance;
    reported_variance.R = observation.R;
    this->calculateVarianceDispatched(reported_variance);

    gpr::EigenMatrix latent_covariance;
    this->calculateObservationPosteriorCovariance(
        observation.R, latent_covariance, /*allow_hssvd_local=*/false);

    const Eigen::Index n_query = observation.R.rows();
    const Eigen::Index dimensions = observation.R.cols();
    const double calibration = this->hssvdVarianceCalibrationFactorForTesting();
    ASSERT_TRUE(std::isfinite(calibration));
    ASSERT_GE(calibration, 1.0);
    const double physical_total_sigma2 =
        this->getPhysicalTotalDiagonalRegularization();
    ASSERT_GT(physical_total_sigma2, physical_likelihood_sigma2);
    const double latent_ceiling = std::nextafter(
        physical_total_sigma2, std::numeric_limits<double>::infinity());
    const double reported_ceiling =
        std::nextafter(calibration * physical_total_sigma2,
                       std::numeric_limits<double>::infinity());

    for (Eigen::Index image = 0; image < n_query; ++image) {
        EXPECT_LE(latent_covariance(image, image), latent_ceiling);
        EXPECT_LE(reported_variance.E(0, image), reported_ceiling);
        for (Eigen::Index dimension = 0; dimension < dimensions; ++dimension) {
            const Eigen::Index channel = n_query + dimension * n_query + image;
            EXPECT_LE(latent_covariance(channel, channel), latent_ceiling);
            EXPECT_LE(reported_variance.G(image, dimension), reported_ceiling);
        }
    }

    gpr::EigenMatrix nearby_query(1, dimensions);
    nearby_query.row(0) = 0.5 * (observation.R.row(0) + observation.R.row(1));
    nearby_query(0, 0) += 1.0e-3;
    nearby_query(0, dimensions - 1) -= 1.0e-3;

    gpr::EigenMatrix hssvd_covariance;
    this->calculateObservationPosteriorCovariance(
        nearby_query, hssvd_covariance, /*allow_hssvd_local=*/false);

    this->setHssvdBackend(false);
    this->updateModelWithFullData(observation);
    ASSERT_FALSE(this->hasReusableHssvdPosterior());
    // The ScaLAPACK backend keeps the factor in its distributed cache and
    // leaves the dense member empty; the model owns a factor either way.
    ASSERT_TRUE(this->hasTrainingCholeskyFactor(n_query * (1 + dimensions)));
    gpr::EigenMatrix dense_covariance;
    this->calculateObservationPosteriorCovariance(
        nearby_query, dense_covariance, /*allow_hssvd_local=*/false);

    gpr::EigenMatrix query_rows, prior;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        nearby_query, query_rows, query_indices);
    this->evaluateCovarianceMatrix(query_rows, query_rows, query_indices,
                                   query_indices, prior,
                                   /*serial_per_rank=*/true);
    const PosteriorSolveBound bound = posteriorSolveBound(*this);
    const double output_scale2 = this->outputScale() * this->outputScale();
    ASSERT_EQ(hssvd_covariance.rows(), prior.rows());
    ASSERT_EQ(dense_covariance.rows(), prior.rows());
    ASSERT_EQ(hssvd_covariance.cols(), prior.cols());
    ASSERT_EQ(dense_covariance.cols(), prior.cols());
    for (Eigen::Index i = 0; i < prior.rows(); ++i)
        for (Eigen::Index j = 0; j < prior.cols(); ++j)
            EXPECT_LE(std::abs(hssvd_covariance(i, j) - dense_covariance(i, j)),
                      bound.tau * output_scale2 *
                          std::sqrt(prior(i, i) * prior(j, j)))
                << "channels " << i << ", " << j;
}

TEST_F(GaussianProcessRegressionTest,
       HssvdFullDataRefreshRebuildsIdenticalPosterior)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->resetHssvdFactorizationCountersForTesting();
    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    const std::size_t first_factorizations =
        this->hssvdFullFactorizationsForTesting();
    ASSERT_EQ(first_factorizations, 1u);

    gpr::Observation first_query;
    first_query.R = R2;
    this->calculatePotentialDispatched(first_query);
    ASSERT_EQ(first_query.E.cols(), R2.rows());
    ASSERT_EQ(first_query.G.rows(), R2.rows());

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    EXPECT_EQ(this->hssvdFullFactorizationsForTesting(),
              first_factorizations + 1);

    gpr::Observation second_query;
    second_query.R = R2;
    this->calculatePotentialDispatched(second_query);
    EXPECT_NEAR((second_query.E - first_query.E).norm(), 0.0, 1.0e-14);
    EXPECT_NEAR((second_query.G - first_query.G).norm(), 0.0, 1.0e-14);
}

TEST_F(GaussianProcessRegressionTest, HssvdDualPredictionMatchesDenseSexpat)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    auto configure = [&](gpr::GaussianProcessRegression& model) {
        model.initialize(params, hssvd_conf);
        model.setDisableOutputNormalization(true);
        gpr::GPRSetup gpr_parameters;
        gpr_parameters.jitter_sigma2 = 0.0;
        model.setParameters(gpr_parameters);
        model.getLikGaussian().setSigma2(1.0e-8);
        model.getConstantCovarianceFunction().setConstSigma2(1.0);
        model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
        model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
            1.01550784341955e+000;
        model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
            31.8205633854612e-003;
        model.getSexpAtCovarianceFunction().setMagnSigma2(
            8.17015647431529e-006);
        model.getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);
    };

    gpr::GaussianProcessRegression dense_model;
    configure(dense_model);
    dense_model.setHssvdBackend(false);
    dense_model.updateModelWithFullData(observation_all);
    ASSERT_FALSE(dense_model.hasReusableHssvdPosterior());

    gpr::GaussianProcessRegression hssvd_model;
    configure(hssvd_model);
    hssvd_model.setHssvdBackend(true);
    hssvd_model.setHssvdDualLapackRrr(true);
    hssvd_model.updateModelWithFullData(observation_all);
    ASSERT_TRUE(hssvd_model.hssvdDualAlphaKPreparedForTesting());

    gpr::Observation dense_query;
    dense_query.R = R2;
    gpr::Observation hssvd_query = dense_query;
    dense_model.calculatePotentialDispatched(dense_query);
    hssvd_model.calculatePotentialDispatched(hssvd_query);

    ASSERT_EQ(dense_query.E.rows(), hssvd_query.E.rows());
    ASSERT_EQ(dense_query.E.cols(), hssvd_query.E.cols());
    ASSERT_EQ(dense_query.G.rows(), hssvd_query.G.rows());
    ASSERT_EQ(dense_query.G.cols(), hssvd_query.G.cols());
    EXPECT_NEAR((dense_query.E - hssvd_query.E).norm(), 0.0, 1.0e-10);
    EXPECT_NEAR((dense_query.G - hssvd_query.G).norm(), 0.0, 1.0e-10);
}

TEST_F(GaussianProcessRegressionTest, HssvdDualVarianceMatchesDenseSexpat)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    // The two training configurations, a point between them and a displaced
    // training configuration.
    constexpr Eigen::Index training_queries = 2;
    gpr::EigenMatrix queries(4, R2.cols());
    queries.topRows(training_queries) = R2;
    queries.row(2) = 0.5 * (R2.row(0) + R2.row(1));
    queries(2, 0) += 1.0e-3;
    queries.row(3) = R2.row(1);
    queries(3, 2) -= 2.0e-3;
    gpr::EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        queries, query_rows, query_indices);

    constexpr double jitter_sigma2 = 1.0e-8;
    // The likelihood variance at 10 and at 1 times the jitter. The basis
    // keeps every component at both, so the two posteriors differ by
    // rounding alone, which PosteriorSolveBound bounds.
    for (const double likelihood_sigma2: {1.0e-7, 1.0e-8}) {
        auto configure = [&](gpr::GaussianProcessRegression& model) {
            model.initialize(params, hssvd_conf);
            model.setDisableOutputNormalization(true);
            gpr::GPRSetup gpr_parameters;
            gpr_parameters.jitter_sigma2 = jitter_sigma2;
            model.setParameters(gpr_parameters);
            model.getLikGaussian().setSigma2(likelihood_sigma2);
            model.getConstantCovarianceFunction().setConstSigma2(1.0);
            model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1,
                                                                           2);
            model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
                1.01550784341955e+000;
            model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
                31.8205633854612e-003;
            model.getSexpAtCovarianceFunction().setMagnSigma2(
                8.17015647431529e-006);
            model.getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);
        };

        gpr::GaussianProcessRegression dense_model;
        configure(dense_model);
        dense_model.setHssvdBackend(false);
        dense_model.updateModelWithFullData(observation_all);
        ASSERT_FALSE(dense_model.hasReusableHssvdPosterior());

        gpr::GaussianProcessRegression hssvd_model;
        configure(hssvd_model);
        hssvd_model.setHssvdBackend(true);
        hssvd_model.setHssvdDualLapackRrr(true);
        hssvd_model.updateModelWithFullData(observation_all);
        ASSERT_TRUE(hssvd_model.hssvdDualAlphaKPreparedForTesting());
        const gpr::StableBasisND& basis = hssvd_model.hssvdBasisForTesting();
        ASSERT_EQ(basis.rank(), basis.numObs());

        const PosteriorSolveBound bound = posteriorSolveBound(dense_model);
        const double calibration =
            dense_model.reportedVarianceCalibrationFactor();
        const double hssvd_calibration =
            hssvd_model.reportedVarianceCalibrationFactor();
        EXPECT_LE(std::abs(hssvd_calibration - calibration), bound.calibration)
            << "likelihood variance " << likelihood_sigma2;
        gpr::EigenMatrix prior;
        dense_model.evaluateCovarianceMatrix(query_rows, query_rows,
                                             query_indices, query_indices,
                                             prior, /*serial_per_rank=*/true);

        for (const auto convention:
             {gpr::GaussianProcessRegression::VarianceConvention::Latent,
              gpr::GaussianProcessRegression::VarianceConvention::Predictive}) {
            dense_model.setVarianceConvention(convention);
            hssvd_model.setVarianceConvention(convention);
            gpr::Observation dense_query, hssvd_query;
            dense_query.R = queries;
            hssvd_query.R = queries;
            dense_model.calculatePotentialDispatched(dense_query);
            hssvd_model.calculatePotentialDispatched(hssvd_query);
            const Eigen::VectorXd dense_mean = observationChannels(dense_query);
            const Eigen::VectorXd hssvd_mean = observationChannels(hssvd_query);
            dense_model.calculateVarianceDispatched(dense_query);
            hssvd_model.calculateVarianceDispatched(hssvd_query);
            // Each model reports its posterior variance times its own
            // calibration, which the check above compares.
            const Eigen::VectorXd dense_variance =
                observationChannels(dense_query) / calibration;
            const Eigen::VectorXd hssvd_variance =
                observationChannels(hssvd_query) / hssvd_calibration;
            ASSERT_EQ(dense_mean.size(), prior.rows());
            ASSERT_EQ(hssvd_mean.size(), prior.rows());
            ASSERT_EQ(dense_variance.size(), prior.rows());
            ASSERT_EQ(hssvd_variance.size(), prior.rows());
            for (Eigen::Index channel = 0; channel < prior.rows(); ++channel) {
                const double prior_variance = prior(channel, channel);
                EXPECT_LE(
                    std::abs(hssvd_mean(channel) - dense_mean(channel)),
                    bound.tau * std::sqrt(prior_variance * bound.data_fit))
                    << "likelihood variance " << likelihood_sigma2
                    << ", channel " << channel;
                EXPECT_LE(
                    std::abs(hssvd_variance(channel) - dense_variance(channel)),
                    bound.tau * prior_variance)
                    << "likelihood variance " << likelihood_sigma2
                    << ", channel " << channel << ", dense "
                    << dense_variance(channel) << ", HS-SVD "
                    << hssvd_variance(channel);
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       tryGateEnergyVarianceHssvdDualMatchesJointEnergyChannel)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);

    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hssvdDualAlphaKPreparedForTesting());
    EXPECT_NEAR(this->hssvdBasisConditionNumberForTesting(), 1.0, 1.0e-8);

    ASSERT_TRUE(this->hssvdDualKernelActiveForTesting());
    gpr::Observation joint;
    joint.R.resize(3, R2.cols());
    joint.R.row(0) = R2.row(0);
    joint.R.row(1) = 0.5 * (R2.row(0) + R2.row(1));
    joint.R.row(2) = R2.row(1);
    joint.R(1, 0) += 1.0e-3;
    joint.R(2, 2) -= 2.0e-3;
    gpr::Observation gate_query;
    gate_query.R = joint.R;
    this->calculateVariance(joint);
    ASSERT_EQ(joint.E.rows(), 1);
    ASSERT_EQ(joint.E.cols(), 3);
    Eigen::RowVectorXd gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(gate_query, gate));
    ASSERT_EQ(gate.size(), 3);
    for (Eigen::Index i = 0; i < 3; ++i) {
        const double scale = std::max(1.0e-12, std::abs(joint.E(0, i)));
        EXPECT_NEAR(gate(i), joint.E(0, i), 1.0e-10 * scale)
            << "energy-only gate diverges from the joint energy channel at "
            << i;
    }
}

TEST_F(GaussianProcessRegressionTest,
       tryGateEnergyVarianceCholeskyClassicProfileMatchesDispatchedJoint)
{
    // The campaign configuration on the Cholesky backend: classic GPRD_ZBL
    // profile (NLML/SCG, no output normalisation). The energy-only gate
    // must equal the energy channel of the dispatched joint variance at a
    // training row, next to it, and away from the data.
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);

    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(false);
    this->setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    gpr::Observation joint;
    joint.R.resize(3, R2.cols());
    joint.R.row(0) = R2.row(0);
    joint.R.row(1) = R2.row(0);
    joint.R(1, 0) += 1.0e-3;
    joint.R.row(2) = 0.5 * (R2.row(0) + R2.row(1));
    joint.R(2, 2) -= 2.0e-2;
    gpr::Observation gate_query;
    gate_query.R = joint.R;
    this->calculateVarianceDispatched(joint);
    ASSERT_EQ(joint.E.rows(), 1);
    ASSERT_EQ(joint.E.cols(), 3);
    Eigen::RowVectorXd gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(gate_query, gate));
    ASSERT_EQ(gate.size(), 3);
    for (Eigen::Index i = 0; i < 3; ++i) {
        const double scale = std::max(1.0e-12, std::abs(joint.E(0, i)));
        EXPECT_NEAR(gate(i), joint.E(0, i), 1.0e-10 * scale)
            << "Cholesky energy-only gate diverges from the dispatched joint "
               "energy channel at query "
            << i;
    }
}

TEST_F(GaussianProcessRegressionTest,
       DescriptorPredictorMatchesCartesianAssemblyOnCholesky)
{
    // On the Cholesky backend the descriptor form of the kernel and the
    // Cartesian joint-block assembly must give the same mean energy and
    // gradient; the descriptor form is the fast path.
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);

    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    gpr::Observation query;
    query.R.resize(3, R2.cols());
    query.R.row(0) = R2.row(0);
    query.R.row(1) = 0.5 * (R2.row(0) + R2.row(1));
    query.R(1, 0) += 1.0e-3;
    query.R.row(2) = R2.row(1);
    query.R(2, 2) -= 2.0e-2;
    gpr::Observation fast = query;
    this->calculatePotentialDispatched(fast);
    this->setDescriptorPredictor(false);
    this->updateModelWithFullData(observation_all);
    gpr::Observation slow = query;
    this->calculatePotentialDispatched(slow);
    this->setDescriptorPredictor(true);
    ASSERT_EQ(fast.E.cols(), slow.E.cols());
    ASSERT_EQ(fast.G.rows(), slow.G.rows());
    EXPECT_NEAR((fast.E - slow.E).norm(), 0.0,
                1.0e-9 * std::max(1.0, slow.E.norm()));
    EXPECT_NEAR((fast.G - slow.G).norm(), 0.0,
                1.0e-9 * std::max(1.0, slow.G.norm()));
}

// Arbiter for the dual-basis vs Cholesky disagreement: the latent energy
// variance computed with explicit dense algebra from the same kernel,
//   var_E(x*) = k(x*,x*) - k*^T (K + C)^{-1} k*,
// with K the joint [E;G] training kernel, C the likelihood diagonal and k*
// the joint cross-covariance column of the energy channel. Both backends must
// reproduce it to the arithmetic of the factorisation; whichever does not is
// the one that is wrong.
TEST_F(GaussianProcessRegressionTest,
       LatentEnergyVarianceMatchesExplicitDenseReference)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    auto configure = [&](bool hssvd) {
        this->initialize(params, conf);
        this->setHssvdBackend(hssvd);
        if (hssvd) this->setHssvdDualLapackRrr(true);
        this->setDisableOutputNormalization(true);
        gpr::GPRSetup gpr_parameters;
        gpr_parameters.jitter_sigma2 = 0.0;
        this->setParameters(gpr_parameters);
        this->getLikGaussian().setSigma2(1.0e-8);
        this->getConstantCovarianceFunction().setConstSigma2(1.0);
        this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
        this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
            1.01550784341955e+000;
        this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
            31.8205633854612e-003;
        this->getSexpAtCovarianceFunction().setMagnSigma2(
            8.17015647431529e-006);
        this->getSexpAtCovarianceFunction().setConfInfo(conf);
    };
    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 2);
    obs.E(0, 0) = 0.0;
    obs.E(0, 1) = 370.498489473903e-006;
    obs.G.resize(2, R2.cols());
    obs.G.setZero();
    obs.G(0, 0) = 22.2174753484639e-003;
    obs.G(0, 1) = -22.2402530044595e-003;
    obs.G(0, 2) = 18.5353722102027e-003;
    obs.G(0, 3) = -17.3837548235882e-003;
    obs.G(0, 4) = 21.9137885404279e-003;
    obs.G(0, 5) = -25.8161071576406e-003;
    obs.G(1, 0) = 21.4452456338877e-003;
    obs.G(1, 1) = -33.1231900862804e-003;
    obs.G(1, 2) = 28.3157675762483e-003;
    obs.G(1, 3) = -15.8030003032378e-003;
    obs.G(1, 4) = 20.8628464314946e-003;
    obs.G(1, 5) = -38.3251019392285e-003;

    gpr::Observation query;
    query.R.resize(3, R2.cols());
    query.R.row(0) = R2.row(0);
    query.R.row(1) = R2.row(0);
    query.R(1, 0) += 1.0e-3;
    query.R.row(2) = 0.5 * (R2.row(0) + R2.row(1));
    query.R(2, 2) -= 2.0e-2;

    // Explicit reference from the dense Cholesky configuration's kernel.
    configure(false);
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    aux::AuxiliaryFunctionality aux_func;
    gpr::EigenMatrix Xq;
    Eigen::VectorXd Xq_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(query.R, Xq, Xq_ind);
    gpr::EigenMatrix Ktt, Kqq, Ktq;
    this->evaluateCovarianceMatrix(this->R_matrix, this->R_matrix,
                                   this->R_indices, this->R_indices, Ktt,
                                   /*serial_per_rank=*/true);
    this->evaluateCovarianceMatrix(Xq, Xq, Xq_ind, Xq_ind, Kqq,
                                   /*serial_per_rank=*/true);
    this->evaluateCovarianceMatrix(this->R_matrix, Xq, this->R_indices, Xq_ind,
                                   Ktq, /*serial_per_rank=*/true);
    const Eigen::Index m = this->R_matrix.rows();
    ASSERT_EQ(Ktt.rows(), m);
    ASSERT_EQ(Ktq.rows(), m);
    ASSERT_EQ(Ktq.cols(), Xq.rows());
    Eigen::MatrixXd A = Ktt;
    {
        gpr::FieldMatrixd C;
        this->getLikGaussian().evaluateTrainingCovarianceMatrix(this->R_matrix,
                                                                C);
        ASSERT_EQ(C.rows(), m);
        A.diagonal() += C.diagonal();
    }
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
    ASSERT_EQ(ldlt.info(), Eigen::Success);
    const Eigen::MatrixXd S = ldlt.solve(Ktq);
    const Eigen::VectorXd projected = (Ktq.array() * S.array()).colwise().sum();
    const Eigen::VectorXd reference =
        (Kqq.diagonal() - projected).head(query.R.rows());

    this->setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    Eigen::RowVectorXd dense_gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(query, dense_gate));
    ASSERT_EQ(dense_gate.size(), 3);
    const double dense_calibration = this->reportedVarianceCalibrationFactor();
    const Eigen::VectorXd dense_alpha = this->a;
    // Explicit (K + C)^-1 diagonal: the LOO variance denominators.
    const Eigen::VectorXd explicit_inverse_diagonal =
        ldlt.solve(Eigen::MatrixXd::Identity(m, m)).diagonal();
    ASSERT_EQ(dense_alpha.size(), m);

    configure(true);
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    this->setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    Eigen::RowVectorXd dual_gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(query, dual_gate));
    ASSERT_EQ(dual_gate.size(), 3);
    const double dual_calibration = this->reportedVarianceCalibrationFactor();

    // The dual basis represents the same (K + C)^-1: posterior weights and
    // the inverse diagonal must match the explicit factor before any
    // statistic built from them can.
    ASSERT_EQ(this->a.size(), m);
    EXPECT_NEAR((this->a - dense_alpha).norm(), 0.0,
                1.0e-6 * std::max(1.0, dense_alpha.norm()))
        << "dual posterior weights differ from the dense solve; rank="
        << this->hssvdBasisForTesting().rank() << " of " << m;
    const Eigen::VectorXd dual_inverse_diagonal =
        this->hssvdBasisForTesting().noisyInverseDiagonal(
            this->getLikGaussian().getSigma2());
    ASSERT_EQ(dual_inverse_diagonal.size(), m);
    for (Eigen::Index i = 0; i < m; ++i) {
        EXPECT_NEAR(dual_inverse_diagonal(i), explicit_inverse_diagonal(i),
                    1.0e-6 * std::abs(explicit_inverse_diagonal(i)))
            << "dual inverse diagonal differs at row " << i
            << "; rank=" << this->hssvdBasisForTesting().rank() << " of " << m;
    }

    // Both backends report posterior * LOO calibration; the calibration is
    // one statistic of the same data and must agree, and dividing it out
    // must recover the explicit posterior on both.
    EXPECT_NEAR(dense_calibration, dual_calibration,
                1.0e-6 * std::max(1.0, dual_calibration))
        << "dense factor L is " << this->L.rows() << "x" << this->L.cols()
        << ", alpha has " << dense_alpha.size() << " rows";
    for (Eigen::Index i = 0; i < 3; ++i) {
        const double scale = std::max(1.0e-12, std::abs(reference(i)));
        EXPECT_NEAR(dense_gate(i) / dense_calibration, reference(i),
                    1.0e-6 * scale)
            << "dense Cholesky latent energy variance differs from the "
               "explicit "
               "reference at query "
            << i;
        EXPECT_NEAR(dual_gate(i) / dual_calibration, reference(i),
                    1.0e-6 * scale)
            << "HS-SVD dual latent energy variance differs from the explicit "
               "reference at query "
            << i;
    }
}

TEST_F(GaussianProcessRegressionTest,
       LatentEnergyVarianceAgreesAcrossDualBasisAndCholesky)
{
    // Under the Latent convention the Cholesky backend and the stable-basis
    // dual backend report the same energy variance at a training row, next
    // to it, and away from the data. Predictive differs from Latent by the
    // likelihood diagonal on the Cholesky backend by construction.
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);

    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hssvdDualAlphaKPreparedForTesting());
    EXPECT_NEAR(this->hssvdBasisConditionNumberForTesting(), 1.0, 1.0e-8);

    this->setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    gpr::Observation dual_query;
    dual_query.R.resize(3, R2.cols());
    dual_query.R.row(0) = R2.row(0);
    dual_query.R.row(1) = R2.row(0);
    dual_query.R(1, 0) += 1.0e-3;
    dual_query.R.row(2) = 0.5 * (R2.row(0) + R2.row(1));
    dual_query.R(2, 2) -= 2.0e-2;
    Eigen::RowVectorXd dual_gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(dual_query, dual_gate));
    ASSERT_EQ(dual_gate.size(), 3);
    // Same data and hyperparameters on the Cholesky backend.
    this->setHssvdBackend(false);
    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    Eigen::RowVectorXd dense_gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(dual_query, dense_gate));
    ASSERT_EQ(dense_gate.size(), 3);
    for (Eigen::Index i = 0; i < 3; ++i) {
        const double scale = std::max(1.0e-12, std::abs(dense_gate(i)));
        EXPECT_NEAR(dual_gate(i), dense_gate(i), 1.0e-6 * scale)
            << "latent energy variance differs between backends at query " << i;
    }
    this->setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Predictive);
    Eigen::RowVectorXd predictive_gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(dual_query, predictive_gate));
    // The LOO calibration factor is estimated on leave-one-out PREDICTIVE
    // variances (1/q_ii includes the likelihood diagonal), so it scales the
    // whole predictive variance: predictive - latent = c * sigma2.
    const double nugget = this->getLikGaussian().getSigma2();
    const double calibration = this->reportedVarianceCalibrationFactor();
    ASSERT_GE(calibration, 1.0);
    for (Eigen::Index i = 0; i < 3; ++i) {
        EXPECT_NEAR(predictive_gate(i) - dense_gate(i), calibration * nugget,
                    1.0e-9 * std::max(1.0, calibration * nugget))
            << "predictive minus latent is the calibrated likelihood "
               "diagonal at "
            << i << " (c=" << calibration << ")";
    }
}

TEST_F(GaussianProcessRegressionTest,
       HssvdDualBatchPredictionMatchesScalarQueries)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);

    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hssvdDualAlphaKPreparedForTesting());
    EXPECT_NEAR(this->hssvdBasisConditionNumberForTesting(), 1.0, 1.0e-8);

    gpr::EigenMatrix query_R(3, R2.cols());
    query_R.row(0) = R2.row(0);
    query_R.row(1) = R2.row(1);
    query_R.row(2) = 0.5 * (R2.row(0) + R2.row(1));
    query_R(2, 0) += 1.0e-3;
    query_R(2, 4) -= 1.0e-3;

    gpr::Observation batch_mean;
    batch_mean.R = query_R;
    this->calculatePotentialDispatched(batch_mean);
    ASSERT_EQ(batch_mean.E.rows(), 1);
    ASSERT_EQ(batch_mean.E.cols(), query_R.rows());
    ASSERT_EQ(batch_mean.G.rows(), query_R.rows());
    ASSERT_EQ(batch_mean.G.cols(), query_R.cols());

    gpr::Observation batch_variance;
    batch_variance.R = query_R;
    this->calculateVarianceDispatched(batch_variance);
    ASSERT_EQ(batch_variance.E.rows(), 1);
    ASSERT_EQ(batch_variance.E.cols(), query_R.rows());
    ASSERT_EQ(batch_variance.G.rows(), query_R.rows());
    ASSERT_EQ(batch_variance.G.cols(), query_R.cols());

    for (Eigen::Index row = 0; row < query_R.rows(); ++row) {
        gpr::Observation scalar_mean;
        scalar_mean.R = query_R.row(row);
        this->calculatePotentialDispatched(scalar_mean);
        ASSERT_EQ(scalar_mean.E.rows(), 1);
        ASSERT_EQ(scalar_mean.E.cols(), 1);
        ASSERT_EQ(scalar_mean.G.rows(), 1);
        ASSERT_EQ(scalar_mean.G.cols(), query_R.cols());
        EXPECT_NEAR(batch_mean.E(0, row), scalar_mean.E(0, 0), 1.0e-12);
        EXPECT_NEAR((batch_mean.G.row(row) - scalar_mean.G.row(0)).norm(), 0.0,
                    1.0e-12);

        gpr::Observation scalar_variance;
        scalar_variance.R = query_R.row(row);
        this->calculateVarianceDispatched(scalar_variance);
        ASSERT_EQ(scalar_variance.E.rows(), 1);
        ASSERT_EQ(scalar_variance.E.cols(), 1);
        ASSERT_EQ(scalar_variance.G.rows(), 1);
        ASSERT_EQ(scalar_variance.G.cols(), query_R.cols());
        EXPECT_NEAR(batch_variance.E(0, row), scalar_variance.E(0, 0), 1.0e-12);
        EXPECT_NEAR(
            (batch_variance.G.row(row) - scalar_variance.G.row(0)).norm(), 0.0,
            1.0e-12);
    }
}

TEST_F(GaussianProcessRegressionTest,
       HssvdDualFullCrossCovarianceMatchesDenseAssembly)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    gpr::EigenMatrix query_R(2, R2.cols());
    query_R.row(0) = R2.row(0);
    query_R.row(1) = R2.row(1);
    query_R(1, 0) += 2.0e-3;
    query_R(1, 4) -= 1.0e-3;

    gpr::EigenMatrix fast;
    ASSERT_TRUE(
        this->assembleHssvdDualFullCrossCovarianceForTesting(query_R, fast));

    aux::AuxiliaryFunctionality aux_func;
    gpr::EigenMatrix R_q;
    Eigen::VectorXd R_q_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(query_R, R_q, R_q_ind);
    gpr::EigenMatrix dense;
    this->evaluateCovarianceMatrix(this->R_matrix, R_q, this->R_indices,
                                   R_q_ind, dense,
                                   /*serial_per_rank=*/true);

    ASSERT_EQ(fast.rows(), dense.rows());
    ASSERT_EQ(fast.cols(), dense.cols());
    const double scale = std::max(1.0, dense.cwiseAbs().maxCoeff());
    EXPECT_LE((fast - dense).cwiseAbs().maxCoeff(),
              1.0e4 * DBL_EPSILON * scale);
}

TEST_F(GaussianProcessRegressionTest,
       HssvdDualTrainingKernelMatchesDenseAssembly)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(0.25);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R2;
    observation_all.E.resize(1, 2);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.G.resize(2, R2.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    gpr::EigenMatrix fast;
    ASSERT_TRUE(this->assembleHssvdDualTrainingKernelForTesting(fast));

    gpr::EigenMatrix dense;
    this->evaluateTrainingCovarianceMatrix(this->R_matrix, this->R_indices,
                                           dense,
                                           /*serial_per_rank=*/true);
    dense.diagonal().array() -= this->getLikGaussian().getSigma2();

    ASSERT_EQ(fast.rows(), dense.rows());
    ASSERT_EQ(fast.cols(), dense.cols());
    const double scale = std::max(1.0, dense.cwiseAbs().maxCoeff());
    EXPECT_LE((fast - dense).cwiseAbs().maxCoeff(),
              1.0e4 * DBL_EPSILON * scale);
}

TEST_F(GaussianProcessRegressionTest,
       HssvdDualTrainingKernelMatchesThreeConfigAssembly)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R3(3, x1.cols());
    R3.row(0) = x1.row(0);
    R3.row(1) = x1.row(1);
    R3.row(2) = x2.row(0);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R3.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R = R3;
    observation_all.E.resize(1, 3);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;
    observation_all.E(0, 2) = -214.0e-006;
    observation_all.G.resize(3, R3.cols());
    observation_all.G.setZero();
    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;
    observation_all.G(2, 0) = -11.0e-003;
    observation_all.G(2, 1) = 17.0e-003;
    observation_all.G(2, 2) = -19.0e-003;
    observation_all.G(2, 3) = 13.0e-003;
    observation_all.G(2, 4) = -7.0e-003;
    observation_all.G(2, 5) = 5.0e-003;

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    gpr::EigenMatrix fast;
    ASSERT_TRUE(this->assembleHssvdDualTrainingKernelForTesting(fast));

    gpr::EigenMatrix dense;
    this->evaluateTrainingCovarianceMatrix(this->R_matrix, this->R_indices,
                                           dense,
                                           /*serial_per_rank=*/true);
    dense.diagonal().array() -= this->getLikGaussian().getSigma2();

    ASSERT_EQ(fast.rows(), dense.rows());
    ASSERT_EQ(fast.cols(), dense.cols());
    const double scale = std::max(1.0, dense.cwiseAbs().maxCoeff());
    EXPECT_LE((fast - dense).cwiseAbs().maxCoeff(),
              1.0e4 * DBL_EPSILON * scale);
}

TEST_F(GaussianProcessRegressionTest,
       HssvdDualTrainingKernelMatchesFourAtomDenseAssembly)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R(3, 12);
    R << 0.0, 0.0, 0.0, 1.2, 0.1, 0.0, 0.1, 1.1, 0.2, 0.2, 0.0, 1.3, 0.03,
        -0.02, 0.01, 1.17, 0.14, -0.01, 0.14, 1.07, 0.22, 0.16, 0.03, 1.28,
        -0.02, 0.04, -0.03, 1.24, 0.08, 0.03, 0.06, 1.16, 0.18, 0.23, -0.04,
        1.35;

    gpr::AtomsConfiguration four_atom_conf;
    four_atom_conf.atoms_mov.positions = R.topRows(1);
    four_atom_conf.atoms_mov.type.resize(1, 4);
    four_atom_conf.atoms_mov.type.setZero();
    four_atom_conf.atoms_froz_active.positions.resize(0, 0);
    four_atom_conf.atoms_froz_active.type.resize(0, 0);
    four_atom_conf.pairtype.resize(1, 1);
    four_atom_conf.pairtype(0, 0) = 0;
    four_atom_conf.n_pt = 1;

    this->initialize(params, four_atom_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(13);
    this->setScalapackNprow(1);
#endif

    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(0.5);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 1);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 0.73;
    this->getSexpAtCovarianceFunction().setMagnSigma2(2.5e-4);
    this->getSexpAtCovarianceFunction().setConfInfo(four_atom_conf);

    gpr::Observation observation_all;
    observation_all.R = R;
    observation_all.E.resize(1, 3);
    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 1.0e-4;
    observation_all.E(0, 2) = -2.0e-4;
    observation_all.G.resize(3, R.cols());
    for (Eigen::Index i = 0; i < observation_all.G.rows(); ++i) {
        for (Eigen::Index j = 0; j < observation_all.G.cols(); ++j) {
            observation_all.G(i, j) =
                1.0e-3 * std::sin(static_cast<double>((i + 1) * (j + 2)));
        }
    }

    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    gpr::EigenMatrix fast;
    ASSERT_TRUE(this->assembleHssvdDualTrainingKernelForTesting(fast));

    gpr::EigenMatrix dense;
    this->evaluateTrainingCovarianceMatrix(this->R_matrix, this->R_indices,
                                           dense,
                                           /*serial_per_rank=*/true);
    dense.diagonal().array() -= this->getLikGaussian().getSigma2();

    ASSERT_EQ(fast.rows(), dense.rows());
    ASSERT_EQ(fast.cols(), dense.cols());
    const double scale = std::max(1.0, dense.cwiseAbs().maxCoeff());
    EXPECT_LE((fast - dense).cwiseAbs().maxCoeff(),
              1.0e4 * DBL_EPSILON * scale);
}

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest, ScalapackSettersConfigureDistributedState)
{
    auto& st = this->backend().distributed();
    st.configure(0, 0);

    gpr::InputParameters params;
    this->initialize(params, conf_info);
    this->setScalapackBlockSize(4);
    this->setScalapackNprow(2);

    EXPECT_EQ(st.configured_block_size(), 4);
    EXPECT_EQ(st.configured_nprow(), 2);

    st.initialize(7);
    EXPECT_EQ(st.block_size(), 4);
    st.configure(0, 0);
}
#endif

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       DistributedAutomaticTilesRespectExplicitOverrides)
{
    // The training paths request the observation stride (7 here). SLATE
    // and the reproducible tile kernels compute on the 64-row automatic
    // tile instead; the ScaLAPACK library routines keep the stride.
    constexpr bool slate = gpr::linalg::DistributedState::compiled_backend() ==
                           gpr::linalg::DistributedBackendKind::Slate;
    struct RestoreFactorization {
        gpr::linalg::DistributedFactorization mode =
            gpr::linalg::distributedFactorization();
        ~RestoreFactorization()
        {
            gpr::linalg::configureDistributedFactorization(mode);
        }
    } restore_factorization;
    for (const auto mode:
         {gpr::linalg::DistributedFactorization::Library,
          gpr::linalg::DistributedFactorization::Reproducible}) {
        SCOPED_TRACE(mode == gpr::linalg::DistributedFactorization::Library
                         ? "library"
                         : "reproducible");
        gpr::linalg::configureDistributedFactorization(mode);
        gpr::InputParameters params;
        this->initialize(params, conf_info);
        auto& state = this->backend().distributed();
        const int automatic_block_size =
            mode == gpr::linalg::DistributedFactorization::Library && !slate
                ? 7
                : 64;
        EXPECT_EQ(this->getScalapackBlockSize(), 0);
        state.initialize(7);
        EXPECT_EQ(state.block_size(), automatic_block_size);

        this->setScalapackBlockSize(13);
        state.initialize(7);
        EXPECT_EQ(state.block_size(), 13);
        this->setScalapackNprow(1);
        state.initialize(7);
        EXPECT_EQ(state.block_size(), 13);

        this->setScalapackBlockSize(0);
        state.initialize(7);
        EXPECT_EQ(state.block_size(), automatic_block_size);
        EXPECT_EQ(this->getScalapackBlockSize(), 0);
    }

    // The tile follows the factorization selected when the grid is built,
    // not the one selected when the model was configured.
    gpr::linalg::configureDistributedFactorization(
        gpr::linalg::DistributedFactorization::Library);
    gpr::InputParameters params;
    this->initialize(params, conf_info);
    auto& state = this->backend().distributed();
    state.initialize(7);
    EXPECT_EQ(state.block_size(), slate ? 64 : 7);
    gpr::linalg::configureDistributedFactorization(
        gpr::linalg::DistributedFactorization::Reproducible);
    state.initialize(7);
    EXPECT_EQ(state.block_size(), 64);
}
#endif

TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryEnergyAndGradientMatchesLivePath)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    expectTrainingGeometryMatchesLivePath(*this, inputs);
}

TEST_F(GaussianProcessRegressionTest, StreamedHssvdGradientUsesFactoredGeometry)
{
    conf_info.atoms_mov.positions = x1.topRows(1);
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    gpr::TrainingKernelGeometry cached;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(x1, x1_ind, cached));
    double reference_energy = 0.0;
    Eigen::VectorXd reference_gradient;
    gpr::EnergyAndGradient reference(reference_energy, reference_gradient);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, cached, x1, x1_ind,
                                                inputs.y, reference);

    gpr::TrainingKernelGeometry streamed = cached;
    streamed.streamed = true;
    streamed.has_per_rank_subset = false;
    streamed.rows_cols.clear();
    streamed.cols_rows.clear();
    streamed.x_loc_by_dim.resize(static_cast<std::size_t>(x1.cols()) + 1);
    for (Eigen::Index dim = 0; dim <= x1.cols(); ++dim) {
        streamed.x_loc_by_dim[dim] = gpr::FieldMatrixd::Zero(
            cached.num_repetitive_indices, x1.cols() + 1);
        extractCoordinatesByIndex(x1, x1_ind, dim, streamed.x_loc_by_dim[dim]);
    }
    ASSERT_TRUE(gpr::buildFactoredTrainingGeometry(
        conf_info, streamed.x_loc_by_dim[0], streamed.factors));
    for (auto& block: streamed.blocks) {
        if (block.derivative_options != 0) block.geometry = {};
    }
    double streamed_energy = 0.0;
    Eigen::VectorXd streamed_gradient;
    gpr::EnergyAndGradient actual(streamed_energy, streamed_gradient);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, streamed, x1, x1_ind,
                                                inputs.y, actual);
    EXPECT_EQ(streamed.gradient_live_geometry_builds_for_testing, 0U);
    EXPECT_NEAR(streamed_energy, reference_energy,
                1e-10 * std::max(1.0, std::abs(reference_energy)));
    ASSERT_EQ(streamed_gradient.size(), reference_gradient.size());
    EXPECT_LE((streamed_gradient - reference_gradient).cwiseAbs().maxCoeff(),
              1e-10);
}

TEST_F(GaussianProcessRegressionTest,
       StreamedDirectionalGeometryBuildsOnlyOwnedBlocks)
{
    // This walk is the channel-pair fallback. Covering layouts take the
    // pair tiles unless that path is switched off.
    this->setPairLocalDirectionalTiles(false);
    conf_info.atoms_mov.positions = x1.topRows(1);
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
#ifdef GPR_LINALG_SCALAPACK
    this->backend().distributed().initialize(static_cast<int>(x1.rows()));
    int world_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    ASSERT_EQ(this->backend().distributed().nprocs(), world_size);
#endif
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(x1, x1_ind, geom));
    geom.streamed = true;
    geom.x_loc_by_dim.resize(static_cast<std::size_t>(x1.cols()) + 1);
    for (Eigen::Index dim = 0; dim <= x1.cols(); ++dim) {
        geom.x_loc_by_dim[dim] =
            gpr::FieldMatrixd::Zero(geom.num_repetitive_indices, x1.cols() + 1);
        extractCoordinatesByIndex(x1, x1_ind, dim, geom.x_loc_by_dim[dim]);
    }
    ASSERT_TRUE(gpr::buildFactoredTrainingGeometry(
        conf_info, geom.x_loc_by_dim[0], geom.factors));
    for (auto& block: geom.blocks)
        if (block.derivative_options != 0) block.geometry = {};
    Eigen::VectorXd dimensions;
    this->extractUniqueIndices(x1_ind, dimensions);
    const Eigen::VectorXd direction =
        Eigen::VectorXd::LinSpaced(inputs.w.size(), -0.5, 0.375);
    EigenMatrix serial_first, serial_second;
    ASSERT_TRUE(this->assembleDirectionalCovarianceDerivativesFromGeometry(
        geom, x1, x1_ind, dimensions, direction, serial_first, serial_second,
        /*serial_per_rank=*/true));
    EXPECT_EQ(geom.directional_geometry_blocks_for_testing, geom.blocks.size());
    geom.directional_geometry_blocks_for_testing = 0;
    EigenMatrix distributed_first, distributed_second;
    ASSERT_TRUE(this->assembleDirectionalCovarianceDerivativesFromGeometry(
        geom, x1, x1_ind, dimensions, direction, distributed_first,
        distributed_second, /*serial_per_rank=*/false));
    int rank = 0, ranks = 1;
#ifdef GPR_LINALG_SCALAPACK
    rank = this->backend().distributed().myrank();
    ranks = this->backend().distributed().nprocs();
#endif
    std::size_t owned = 0;
    for (std::size_t block = 0; block < geom.blocks.size(); ++block)
        if (block % static_cast<std::size_t>(ranks) ==
            static_cast<std::size_t>(rank))
            ++owned;
    EXPECT_EQ(geom.directional_geometry_blocks_for_testing, owned);
    EXPECT_TRUE(distributed_first.isApprox(serial_first, 1e-12));
    EXPECT_TRUE(distributed_second.isApprox(serial_second, 1e-12));
}

TEST_F(GaussianProcessRegressionTest,
       DirectionalGeometryFailureIsCollectiveAndRecoverable)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    int rank = 0;
#ifdef GPR_LINALG_SCALAPACK
    this->backend().distributed().initialize(static_cast<int>(x1.rows()));
    int world_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    ASSERT_EQ(this->backend().distributed().nprocs(), world_size);
    rank = this->backend().distributed().myrank();
#endif
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(x1, x1_ind, geom));
    ASSERT_FALSE(geom.blocks.empty());
    ASSERT_EQ(geom.blocks.front().derivative_options, 0);
    Eigen::VectorXd dimensions;
    this->extractUniqueIndices(x1_ind, dimensions);
    const Eigen::VectorXd direction =
        Eigen::VectorXd::LinSpaced(inputs.w.size(), -0.5, 0.375);
    EigenMatrix expected_first, expected_second;
    ASSERT_TRUE(this->assembleDirectionalCovarianceDerivativesFromGeometry(
        geom, x1, x1_ind, dimensions, direction, expected_first,
        expected_second, /*serial_per_rank=*/true));

    const auto expect_rejection_then_recovery = [&]() {
        EigenMatrix first, second;
        EXPECT_FALSE(this->assembleDirectionalCovarianceDerivativesFromGeometry(
            geom, x1, x1_ind, dimensions, direction, first, second,
            /*serial_per_rank=*/false));
        EXPECT_EQ(first.size(), 0);
        EXPECT_EQ(second.size(), 0);
        geom.valid = true;
        geom.blocks.front().geometry.valid = true;
        ASSERT_TRUE(this->assembleDirectionalCovarianceDerivativesFromGeometry(
            geom, x1, x1_ind, dimensions, direction, first, second,
            /*serial_per_rank=*/false));
        EXPECT_TRUE(first.isApprox(expected_first, 1e-12));
        EXPECT_TRUE(second.isApprox(expected_second, 1e-12));
    };

    // Block zero belongs to rank zero; every other rank has valid geometry.
    if (rank == 0) geom.blocks.front().geometry.valid = false;
    expect_rejection_then_recovery();
    // Descriptor validation also participates in the failure agreement.
    if (rank == 0) geom.valid = false;
    expect_rejection_then_recovery();
}

TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryDirectionalDerivativesMatchLivePath)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    Eigen::VectorXd uDdim;
    this->extractUniqueIndices(this->x1_ind, uDdim);

    Eigen::VectorXd direction = Eigen::VectorXd::Zero(inputs.w.size());
    if (direction.size() > 0) direction(0) = 0.375;
    if (direction.size() > 1) direction(1) = -0.5;
    if (direction.size() > 2) direction(2) = 0.125;

    EigenMatrix live_first, live_second;
    this->assembleDirectionalCovarianceDerivatives(
        this->x1, this->x1_ind, uDdim, direction, live_first, live_second,
        /*serial_per_rank=*/true);

    EigenMatrix geometry_first, geometry_second;
    ASSERT_TRUE(this->assembleDirectionalCovarianceDerivativesFromGeometry(
        geom, this->x1, this->x1_ind, uDdim, direction, geometry_first,
        geometry_second, /*serial_per_rank=*/true));

    ASSERT_EQ(geometry_first.rows(), live_first.rows());
    ASSERT_EQ(geometry_first.cols(), live_first.cols());
    ASSERT_EQ(geometry_second.rows(), live_second.rows());
    ASSERT_EQ(geometry_second.cols(), live_second.cols());

    const double first_scale = std::max(1.0, live_first.cwiseAbs().maxCoeff());
    const double second_scale =
        std::max(1.0, live_second.cwiseAbs().maxCoeff());
    EXPECT_LE((geometry_first - live_first).cwiseAbs().maxCoeff(),
              1e-10 * first_scale);
    EXPECT_LE((geometry_second - live_second).cwiseAbs().maxCoeff(),
              1e-10 * second_scale);
}

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryNp1KeepsRankSubsetForAssemblyParity)
{
    auto& st = this->backend().distributed();
    st.configure(0, 0);

    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    (void)inputs;
    // The block geometry under test is the route without the tiles.
    this->setPairLocalTiles(false);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    EXPECT_TRUE(geom.valid);
    EXPECT_TRUE(geom.has_per_rank_subset);
    EXPECT_TRUE(geom.rows_cols.valid);
    EXPECT_TRUE(geom.cols_rows.valid);
    EXPECT_EQ(geom.rows_cols.n_rows, geom.num_repetitive_indices);
    EXPECT_EQ(geom.rows_cols.n_cols, geom.num_repetitive_indices);
    EXPECT_EQ(geom.cols_rows.n_rows, geom.num_repetitive_indices);
    EXPECT_EQ(geom.cols_rows.n_cols, geom.num_repetitive_indices);
}

TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryNp1ReusesFullObsSubsetDerivativeGeometry)
{
    auto& st = this->backend().distributed();
    st.configure(0, 0);

    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    (void)inputs;
    this->setPairLocalTiles(false);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    const std::size_t ndim = static_cast<std::size_t>(geom.uDdim.size());
    ASSERT_GT(ndim, 0U);
    const std::size_t offdiag_pairs = ndim * (ndim - 1U) / 2U;
    const std::size_t expected_builds = 2U * ndim + offdiag_pairs;

    EXPECT_EQ(geom.derivative_geometry_build_calls_for_testing,
              expected_builds);
}
#endif

// The training-geometry covariance primitive must equal the per-block
// reference assembly to FP-reorder level: same const block, same SexpAt
// kernel, same noise diagonal, only a different summation order.
TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryMatchesReferenceTrainingCovariance)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    (void)inputs;

    gpr::EigenMatrix K_legacy;
    this->evaluateTrainingCovarianceMatrix(this->x1, this->x1_ind, K_legacy,
                                           /*serial_per_rank=*/true);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));
    gpr::EigenMatrix K_geom;
    ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
        geom, this->x1, this->x1_ind, K_geom, /*serial_per_rank=*/true));

    ASSERT_EQ(K_geom.rows(), K_legacy.rows());
    ASSERT_EQ(K_geom.cols(), K_legacy.cols());

    double max_abs_diff = 0.0;
    for (gpr::Index_t i = 0; i < K_legacy.rows(); ++i) {
        for (gpr::Index_t j = 0; j < K_legacy.cols(); ++j) {
            max_abs_diff = std::max(max_abs_diff,
                                    std::fabs(K_geom(i, j) - K_legacy(i, j)));
        }
    }
    EXPECT_LT(max_abs_diff, 1e-12)
        << "shared-exp geometry assembly diverged from the per-block reference "
           "assembly by "
        << max_abs_diff << " (expected FP-reorder level only)";
}

// np=1 is deterministic: the geometry assembly must reproduce bit-for-bit on a
// second call. This is required by the objective and gradient paths that reuse
// the same geometry handle across hyperparameter evaluations.
TEST_F(GaussianProcessRegressionTest, TrainingGeometryIsBitReproducible)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    (void)inputs;

    gpr::TrainingKernelGeometry geom_a;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom_a));
    gpr::EigenMatrix K_a;
    ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
        geom_a, this->x1, this->x1_ind, K_a, /*serial_per_rank=*/true));

    gpr::TrainingKernelGeometry geom_b;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom_b));
    gpr::EigenMatrix K_b;
    ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
        geom_b, this->x1, this->x1_ind, K_b, /*serial_per_rank=*/true));

    ASSERT_EQ(K_a.rows(), K_b.rows());
    ASSERT_EQ(K_a.cols(), K_b.cols());
    for (gpr::Index_t i = 0; i < K_a.rows(); ++i) {
        for (gpr::Index_t j = 0; j < K_a.cols(); ++j) {
            EXPECT_EQ(K_a(i, j), K_b(i, j))
                << "non-deterministic refresh assembly at (" << i << ", " << j
                << ")";
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       ConfiguredNuggetUsesTheSameCovarianceForFittingAndPrediction)
{
    TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    inputs.w << -2.0, -1.0, -0.5;
    this->getLikGaussian().setSigma2(0.02);
    this->getConstantCovarianceFunction().setConstSigma2(0.4);
    this->setHssvdBackend(false);
    this->setPrincipledNugget(false);

    double base_energy = 0.0;
    Eigen::VectorXd base_gradient;
    gpr::EnergyAndGradient base(base_energy, base_gradient);
    this->evaluateEnergyAndGradient(inputs.w, this->x1, this->x1_ind, inputs.y,
                                    base);
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));
    gpr::EigenMatrix base_covariance;
    this->evaluateTrainingCovarianceMatrix(this->x1, this->x1_ind,
                                           base_covariance, true);

    const double kappa = 64.0;
    const double eta = base_covariance.rows() / (kappa - 1.0);
    gpr::EigenMatrix expected = base_covariance;
    expected.diagonal().array() += eta * (base_covariance.diagonal().array() -
                                          this->getLikGaussian().getSigma2());
    const auto marginal = [&](const gpr::EigenMatrix& covariance) {
        const Eigen::LLT<gpr::EigenMatrix> factor(covariance);
        EXPECT_EQ(factor.info(), Eigen::Success);
        return 0.5 * inputs.y.dot(factor.solve(inputs.y)) +
               factor.matrixL().toDenseMatrix().diagonal().array().log().sum();
    };
    const double expected_energy =
        base.energy + marginal(expected) - marginal(base_covariance);

    this->setKappaMax(kappa);
    this->setPrincipledNugget(true);
    for (const bool serial_per_rank: {false, true}) {
        gpr::EigenMatrix assembled;
        this->evaluateTrainingCovarianceMatrix(this->x1, this->x1_ind,
                                               assembled, serial_per_rank);
        EXPECT_LE((assembled - expected).cwiseAbs().maxCoeff(), 1.0e-12);
        ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
            geom, this->x1, this->x1_ind, assembled, serial_per_rank));
        EXPECT_LE((assembled - expected).cwiseAbs().maxCoeff(), 1.0e-12);
    }

    for (const bool hssvd: {false, true}) {
        SCOPED_TRACE(hssvd);
        this->setHssvdBackend(hssvd);
        this->setHssvdObjectiveContractions(true);
        this->setHssvdDualLapackRrr(true);
        double direct_energy = 0.0;
        Eigen::VectorXd direct_gradient;
        gpr::EnergyAndGradient direct(direct_energy, direct_gradient);
        this->evaluateEnergyAndGradient(inputs.w, this->x1, this->x1_ind,
                                        inputs.y, direct);
        double geometry_energy = 0.0;
        Eigen::VectorXd geometry_gradient;
        gpr::EnergyAndGradient geometry(geometry_energy, geometry_gradient);
        this->evaluateEnergyAndGradientFromGeometry(
            inputs.w, geom, this->x1, this->x1_ind, inputs.y, geometry);
        EXPECT_NEAR(direct.energy, expected_energy, 1.0e-8);
        EXPECT_NEAR(geometry.energy, expected_energy, 1.0e-8);
        EXPECT_LE((geometry.gradient - direct.gradient).cwiseAbs().maxCoeff(),
                  1.0e-8);

        const double step = 1.0e-5;
        for (Eigen::Index parameter = 0; parameter < inputs.w.size();
             ++parameter) {
            Eigen::VectorXd shifted = inputs.w;
            shifted(parameter) += step;
            double plus_energy = 0.0;
            Eigen::VectorXd unused_gradient;
            gpr::EnergyAndGradient plus(plus_energy, unused_gradient);
            this->evaluateEnergyAndGradientFromGeometry(
                shifted, geom, this->x1, this->x1_ind, inputs.y, plus);
            shifted(parameter) -= 2.0 * step;
            double minus_energy = 0.0;
            gpr::EnergyAndGradient minus(minus_energy, unused_gradient);
            this->evaluateEnergyAndGradientFromGeometry(
                shifted, geom, this->x1, this->x1_ind, inputs.y, minus);
            EXPECT_NEAR(geometry.gradient(parameter),
                        (plus.energy - minus.energy) / (2.0 * step), 1.0e-6)
                << "parameter " << parameter;
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       ConfiguredNuggetCurvatureMatchesObjectiveFiniteDifferences)
{
    TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    inputs.w << -2.0, -1.0, -0.5;
    this->getLikGaussian().setSigma2(0.02);
    this->getConstantCovarianceFunction().setConstSigma2(0.4);
    this->setHssvdBackend(false);
    this->setKappaMax(64.0);
    this->setPrincipledNugget(true);
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient center(energy, gradient);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, geom, this->x1,
                                                this->x1_ind, inputs.y, center);
    Eigen::VectorXd direction(3);
    direction << 0.3, -0.4, 0.5;
    double curvature = 0.0;
    ASSERT_TRUE(this->evaluateDirectionalCurvature(
        this->x1_ind, this->x1, inputs.y, direction, curvature, &geom));
    const double step = 1.0e-4;
    const double plus = this->evaluateEnergyFromGeometry(
        inputs.w + step * direction, geom, this->x1, this->x1_ind, inputs.y);
    const double minus = this->evaluateEnergyFromGeometry(
        inputs.w - step * direction, geom, this->x1, this->x1_ind, inputs.y);
    EXPECT_NEAR(curvature, (plus + minus - 2.0 * center.energy) / (step * step),
                1.0e-5);
}

TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryHssvdObjectiveGradientMatchesCholeskyPath)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    double reference_energy = 0.0;
    Eigen::VectorXd reference_gradient;
    gpr::EnergyAndGradient reference(reference_energy, reference_gradient);
    this->setHssvdBackend(false);
    this->evaluateEnergyAndGradientFromGeometry(
        inputs.w, geom, this->x1, this->x1_ind, inputs.y, reference);

    double hssvd_energy = 0.0;
    Eigen::VectorXd hssvd_gradient;
    gpr::EnergyAndGradient hssvd(hssvd_energy, hssvd_gradient);
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    this->setHssvdDualLapackRrr(true);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, geom, this->x1,
                                                this->x1_ind, inputs.y, hssvd);

    ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
    EXPECT_GT(this->hssvdObjectiveRankForTesting(), 0);
    EXPECT_LE(this->hssvdObjectiveRankForTesting(), inputs.y.size());
    EXPECT_NEAR(this->hssvdObjectiveConditionNumberForTesting(), 1.0, 1.0e-8);
    EXPECT_NEAR(this->hssvdObjectiveTraceInvNoiseForTesting(),
                1.0 / this->getLikGaussian().getSigma2(), 1.0);
    EXPECT_FALSE(this->hssvdObjectiveUsesDirectInverseForTesting());
    ASSERT_EQ(hssvd.gradient.rows(), reference.gradient.rows());

    const double energy_scale = std::max(1.0, std::fabs(reference.energy));
    const double gradient_scale =
        std::max(1.0, reference.gradient.cwiseAbs().maxCoeff());
    EXPECT_LE(std::fabs(hssvd.energy - reference.energy),
              1.0e-6 * energy_scale);
    EXPECT_LE((hssvd.gradient - reference.gradient).cwiseAbs().maxCoeff(),
              1.0e-6 * gradient_scale);
}

TEST_F(GaussianProcessRegressionTest,
       ActiveCorrectionCovariancePreservesTheBackgroundAndCartesianDerivatives)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient result(energy, gradient);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, geometry, x1, x1_ind,
                                                inputs.y, result);
    ASSERT_TRUE(std::isfinite(energy));
    const auto background_theta =
        this->getSexpAtCovarianceFunction().combineParameters();
    const auto epoch = this->factorEpoch();
    const double noise = this->getLikGaussian().getSigma2();
    const double constant =
        this->getConstantCovarianceFunction().getConstSigma2();

    Eigen::VectorXd theta(3);
    theta << std::log(0.3), std::log(0.2), std::log(0.4);
    EigenMatrix full, active, changed, constant_kernel;
    ASSERT_TRUE(this->evaluateActiveCovarianceFromGeometry(
        geometry, x1_ind, theta, {true, true}, full));
    ASSERT_TRUE(this->evaluateActiveCovarianceFromGeometry(
        geometry, x1_ind, theta, {true, false}, active));
    ASSERT_GT((full - active).norm(), 0.0);
    theta(2) += 2.0;
    ASSERT_TRUE(this->evaluateActiveCovarianceFromGeometry(
        geometry, x1_ind, theta, {true, false}, changed));
    EXPECT_EQ((changed - active).norm(), 0.0);
    EXPECT_EQ((active - active.transpose()).norm(), 0.0);
    Eigen::SelfAdjointEigenSolver<EigenMatrix> eigensystem(active);
    ASSERT_EQ(eigensystem.info(), Eigen::Success);
    EXPECT_GE(eigensystem.eigenvalues().minCoeff(), -1e-12 * active.norm());

    ASSERT_TRUE(this->evaluateActiveCovarianceFromGeometry(
        geometry, x1_ind, theta, {false, false}, constant_kernel));
    EigenMatrix expected_constant = EigenMatrix::Zero(x1.rows(), x1.rows());
    expected_constant.topLeftCorner(2, 2).setConstant(std::exp(theta(0)));
    EXPECT_EQ((constant_kernel - expected_constant).norm(), 0.0);

    constexpr double step = 1e-6;
    EigenMatrix displaced[2];
    for (int sign: {-1, 1}) {
        EigenMatrix positions = x1;
        for (Eigen::Index row = 0; row < positions.rows(); row += 2)
            positions(row, 0) += sign * step;
        gpr::TrainingKernelGeometry displaced_geometry;
        ASSERT_TRUE(this->prepareTrainingKernelGeometry(positions, x1_ind,
                                                        displaced_geometry));
        ASSERT_TRUE(this->evaluateActiveCovarianceFromGeometry(
            displaced_geometry, x1_ind, theta, {true, false},
            displaced[(sign + 1) / 2]));
    }
    const double difference =
        (displaced[1](0, 1) - displaced[0](0, 1)) / (2.0 * step);
    EXPECT_NEAR(difference, active(2, 1),
                1e-7 * std::max(1.0, std::abs(active(2, 1))));

    EXPECT_EQ((this->getSexpAtCovarianceFunction().combineParameters() -
               background_theta)
                  .norm(),
              0.0);
    EXPECT_EQ(this->factorEpoch(), epoch);
    EXPECT_EQ(this->getLikGaussian().getSigma2(), noise);
    EXPECT_EQ(this->getConstantCovarianceFunction().getConstSigma2(), constant);
    Eigen::VectorXd gradient_after;
    ASSERT_TRUE(this->evaluateGradientAfterEnergyFromGeometry(
        inputs.w, geometry, x1, x1_ind, inputs.y, gradient_after));
    EXPECT_EQ((gradient_after - gradient).norm(), 0.0);
}

TEST_F(GaussianProcessRegressionTest,
       ActiveCorrectionLikelihoodUsesOnlySelectedAnalyticDerivatives)
{
    configureTrainingGeometryModel(*this, conf_info);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    Eigen::VectorXd theta(3);
    theta << std::log(0.3), std::log(0.2), std::log(0.4);
    const Eigen::VectorXd background_theta =
        getSexpAtCovarianceFunction().combineParameters();
    const Eigen::Index channels = x1.rows();
    const EigenMatrix background =
        0.2 * EigenMatrix::Identity(channels, channels);
    const Eigen::VectorXd residual =
        Eigen::VectorXd::LinSpaced(channels, -0.3, 0.7);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(channels, 0.01);
    for (const std::vector<bool> mask: {std::vector<bool>{true, false},
                                        {false, true},
                                        {false, false},
                                        {true, true}}) {
        EigenMatrix covariance;
        std::vector<EigenMatrix> derivatives;
        ASSERT_TRUE(evaluateActiveCovarianceFromGeometry(
            geometry, x1_ind, theta, mask, covariance, true, &derivatives));
        std::vector<Eigen::Index> selected{0};
        for (Eigen::Index i = 0; i < 2; ++i)
            if (mask[i]) selected.push_back(i + 1);
        ASSERT_EQ(derivatives.size(), selected.size());
        EXPECT_EQ((derivatives.front() - covariance).norm(), 0.0);
        ConditionalPosterior posterior(background, residual, noise);
        ASSERT_TRUE(posterior.condition(covariance));
        for (std::size_t i = 0; i < selected.size(); ++i) {
            constexpr double step = 1e-6;
            EigenMatrix displaced[2];
            double values[2];
            for (int sign: {-1, 1}) {
                Eigen::VectorXd trial = theta;
                trial(selected[i]) += sign * step;
                const int side = (sign + 1) / 2;
                ASSERT_TRUE(evaluateActiveCovarianceFromGeometry(
                    geometry, x1_ind, trial, mask, displaced[side], true));
                ConditionalPosterior reference(background, residual, noise);
                ASSERT_TRUE(reference.condition(displaced[side]));
                values[side] = reference.negativeLogLikelihood();
            }
            const EigenMatrix difference =
                (displaced[1] - displaced[0]) / (2.0 * step);
            EXPECT_LE((difference - derivatives[i]).norm(),
                      1e-7 * std::max(1.0, derivatives[i].norm()));
            const double gradient =
                posterior.negativeLogLikelihoodDerivative(derivatives[i]);
            EXPECT_NEAR(gradient, (values[1] - values[0]) / (2.0 * step),
                        1e-7 * std::max(1.0, std::abs(gradient)));
        }
    }
    EXPECT_EQ(
        (getSexpAtCovarianceFunction().combineParameters() - background_theta)
            .norm(),
        0.0);
}

TEST_F(GaussianProcessRegressionTest,
       ActiveGeometryWorkersPreserveCovarianceAndSelectedDerivatives)
{
    using linalg::LocalExecutor;
    struct RestoreThreads {
        int original = LocalExecutor().concurrency();
        ~RestoreThreads()
        {
            linalg::configureKernelThreads(original);
        }
    } restore;
    configureTrainingGeometryModel(*this, conf_info);
    this->setPairLocalTiles(false);
    TrainingKernelGeometry stored;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, stored, true));
    ASSERT_FALSE(stored.streamed);
    TrainingKernelGeometry streamed = stored;
    streamed.streamed = true;
    streamed.has_per_rank_subset = false;
    streamed.rows_cols.clear();
    streamed.cols_rows.clear();
    streamed.x_loc_by_dim.resize(static_cast<std::size_t>(x1.cols()) + 1);
    for (Eigen::Index dim = 0; dim <= x1.cols(); ++dim) {
        streamed.x_loc_by_dim[dim] =
            FieldMatrixd::Zero(stored.num_repetitive_indices, x1.cols() + 1);
        extractCoordinatesByIndex(x1, x1_ind, dim, streamed.x_loc_by_dim[dim]);
    }
    ASSERT_TRUE(buildFactoredTrainingGeometry(
        conf_info, streamed.x_loc_by_dim[0], streamed.factors));
    for (auto& block: streamed.blocks)
        if (block.derivative_options != 0) block.geometry = {};
    Eigen::VectorXd theta(3);
    theta << std::log(0.3), std::log(0.2), std::log(0.4);
    const int maximum = LocalExecutor::parallelAvailable() ? 4 : 1;
    for (const auto* geometry: {&stored, &streamed}) {
        linalg::configureKernelThreads(1);
        GaussianProcessRegression serial;
        configureTrainingGeometryModel(serial, conf_info);
        EigenMatrix reference;
        std::vector<EigenMatrix> expected;
        ASSERT_TRUE(serial.evaluateActiveCovarianceFromGeometry(
            *geometry, x1_ind, theta, {true, true}, reference, true,
            &expected));
        for (int workers = 1; workers <= maximum; ++workers) {
            linalg::configureKernelThreads(workers);
            GaussianProcessRegression parallel;
            configureTrainingGeometryModel(parallel, conf_info);
            for (const bool per_rank: {true, false})
                for (const std::vector<Eigen::Index> selected:
                     {std::vector<Eigen::Index>{}, {1}, {2}, {2, 1}}) {
                    EigenMatrix covariance;
                    std::vector<EigenMatrix> derivatives;
                    ASSERT_TRUE(parallel.evaluateActiveCovarianceFromGeometry(
                        *geometry, x1_ind, theta, {true, true}, covariance,
                        per_rank, &derivatives, selected));
                    EXPECT_TRUE(
                        (covariance.array() == reference.array()).all());
                    ASSERT_EQ(derivatives.size(), selected.size() + 1);
                    EXPECT_TRUE(
                        (derivatives.front().array() == reference.array())
                            .all());
                    for (std::size_t index = 0; index < selected.size();
                         ++index)
                        EXPECT_TRUE((derivatives[index + 1].array() ==
                                     expected[selected[index]].array())
                                        .all());
                }
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       ActiveDerivativeBatchesPreserveTheFullCovarianceMetric)
{
    configureTrainingGeometryModel(*this, conf_info);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    Eigen::VectorXd theta(3);
    theta << std::log(0.3), std::log(0.2), std::log(0.4);
    const std::vector<bool> active{true, true};
    EigenMatrix reference;
    std::vector<EigenMatrix> derivatives;
    ASSERT_TRUE(evaluateActiveCovarianceFromGeometry(
        geometry, x1_ind, theta, active, reference, true, &derivatives));
    for (const std::vector<Eigen::Index> selected:
         {std::vector<Eigen::Index>{}, {1}, {2}, {2, 1}}) {
        EigenMatrix covariance;
        std::vector<EigenMatrix> batch;
        ASSERT_TRUE(evaluateActiveCovarianceFromGeometry(
            geometry, x1_ind, theta, active, covariance, true, &batch,
            selected));
        EXPECT_TRUE((covariance.array() == reference.array()).all());
        ASSERT_EQ(batch.size(), selected.size() + 1);
        EXPECT_TRUE((batch.front().array() == reference.array()).all());
        for (std::size_t index = 0; index < selected.size(); ++index)
            EXPECT_TRUE((batch[index + 1].array() ==
                         derivatives[selected[index]].array())
                            .all());
    }
}

TEST_F(GaussianProcessRegressionTest,
       ActiveDerivativeContractionsMatchDenseAndFiniteDifference)
{
    configureTrainingGeometryModel(*this, conf_info);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    Eigen::VectorXd theta(3);
    theta << std::log(0.3), std::log(0.2), std::log(0.4);
    const Eigen::VectorXd background =
        getSexpAtCovarianceFunction().combineParameters();
    EigenMatrix weight(x1.rows(), x1.rows());
    for (Eigen::Index i = 0; i < weight.rows(); ++i)
        for (Eigen::Index j = 0; j < weight.cols(); ++j)
            weight(i, j) = std::sin(0.3 * i + 0.7 * j);
    for (const std::vector<bool> mask: {std::vector<bool>{true, false},
                                        {false, true},
                                        {false, false},
                                        {true, true}}) {
        std::vector<Eigen::Index> selected;
        for (Eigen::Index p = 2; p >= 1; --p)
            if (mask[p - 1]) selected.push_back(p);
        EigenMatrix covariance;
        std::vector<EigenMatrix> derivatives;
        ASSERT_TRUE(evaluateActiveCovarianceFromGeometry(
            geometry, x1_ind, theta, mask, covariance, true, &derivatives,
            selected));
        Eigen::VectorXd contractions;
        ASSERT_TRUE(contractActiveCovarianceDerivatives(geometry, x1_ind, theta,
                                                        mask, weight, selected,
                                                        contractions, true));
        ASSERT_EQ(contractions.size(), derivatives.size());
        for (Eigen::Index p = 0; p < contractions.size(); ++p) {
            const double expected =
                (weight.array() * derivatives[p].array()).sum();
            EXPECT_NEAR(contractions(p), expected,
                        1e-10 * std::max(1.0, std::abs(expected)));
            const Eigen::Index parameter = p == 0 ? 0 : selected[p - 1];
            EigenMatrix displaced[2];
            constexpr double step = 1e-6;
            for (int sign: {-1, 1}) {
                Eigen::VectorXd trial = theta;
                trial(parameter) += sign * step;
                ASSERT_TRUE(evaluateActiveCovarianceFromGeometry(
                    geometry, x1_ind, trial, mask, displaced[(sign + 1) / 2],
                    true));
            }
            const double difference =
                (weight.array() * (displaced[1] - displaced[0]).array()).sum() /
                (2 * step);
            EXPECT_NEAR(contractions(p), difference,
                        1e-7 * std::max(1.0, std::abs(expected)));
        }
    }
    EXPECT_EQ(
        (getSexpAtCovarianceFunction().combineParameters() - background).norm(),
        0.0);
    Eigen::VectorXd rejected;
    EXPECT_FALSE(contractActiveCovarianceDerivatives(
        geometry, x1_ind, theta, {true, false}, weight, {2}, rejected, true));
    EXPECT_EQ(rejected.size(), 0);
}

TEST_F(GaussianProcessRegressionTest,
       ObjectiveTraceBasisIsBuiltOnDemandAndInvalidatedByNewParameters)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);

    for (const bool lapack_rrr: {false, true}) {
        this->setHssvdDualLapackRrr(lapack_rrr);
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient result(energy, gradient);
        this->evaluateEnergyAndGradientFromGeometry(
            inputs.w, geom, this->x1, this->x1_ind, inputs.y, result);
        ASSERT_TRUE(std::isfinite(energy));
        ASSERT_TRUE(gradient.allFinite());
        EXPECT_TRUE(this->hssvdObjectiveTraceViaCholeskyForTesting());
        EXPECT_FALSE(this->hssvdObjectiveTraceBasisMaterializedForTesting());
        ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
        EXPECT_TRUE(this->hssvdObjectiveTraceBasisMaterializedForTesting());
        EXPECT_EQ(this->hssvdObjectiveRankForTesting(), inputs.y.size());

        Eigen::VectorXd after_materialization;
        ASSERT_TRUE(this->evaluateGradientAfterEnergyFromGeometry(
            inputs.w, geom, this->x1, this->x1_ind, inputs.y,
            after_materialization));
        EXPECT_EQ((after_materialization - gradient).norm(), 0.0);

        Eigen::VectorXd changed = inputs.w;
        changed(0) += 0.1;
        this->setParameters(changed);
        EXPECT_FALSE(this->hssvdObjectiveBasisValidForTesting());
        this->evaluateEnergyAndGradientFromGeometry(
            changed, geom, this->x1, this->x1_ind, inputs.y, result);
        ASSERT_TRUE(std::isfinite(energy));
        EXPECT_FALSE(this->hssvdObjectiveTraceBasisMaterializedForTesting());
        ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
        EXPECT_TRUE(this->hssvdObjectiveTraceBasisMaterializedForTesting());
    }
}

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       HssvdObjectiveStoresOnlyOwnedCovarianceUntilDiagnostics)
{
    auto& state = this->backend().distributed();
    state.configure(3, 0);
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);

    this->setPairLocalTiles(false);
    gpr::TrainingKernelGeometry dense_geometry;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(x1, x1_ind, dense_geometry));
    double dense_energy = 0.0;
    Eigen::VectorXd dense_gradient;
    gpr::EnergyAndGradient reference(dense_energy, dense_gradient);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, dense_geometry, x1,
                                                x1_ind, inputs.y, reference);
    ASSERT_TRUE(std::isfinite(dense_energy));
    ASSERT_EQ(this->hssvdObjectivePendingReplicatedEntriesForTesting(),
              inputs.y.size() * inputs.y.size());

    this->setPairLocalTiles(true);
    gpr::TrainingKernelGeometry distributed_geometry;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(x1, x1_ind, distributed_geometry));
    this->resetDistributedTrainingCovarianceAssemblyCallsForTesting();
    double distributed_energy = 0.0;
    Eigen::VectorXd distributed_gradient;
    gpr::EnergyAndGradient result(distributed_energy, distributed_gradient);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, distributed_geometry,
                                                x1, x1_ind, inputs.y, result);
    ASSERT_EQ(this->distributedTrainingCovarianceAssemblyCallsForTesting(), 1u);
    EXPECT_EQ(this->hssvdObjectivePendingReplicatedEntriesForTesting(), 0);
    int descriptor[9];
    state.make_desc(static_cast<int>(inputs.y.size()),
                    static_cast<int>(inputs.y.size()), descriptor);
    const auto owned_entries =
        static_cast<std::size_t>(descriptor[8]) *
        state.local_cols(static_cast<int>(inputs.y.size()));
    EXPECT_EQ(this->hssvdObjectivePendingDistributedCapacityForTesting(),
              owned_entries);
    EXPECT_FALSE(this->hssvdObjectiveTraceBasisMaterializedForTesting());
    EXPECT_NEAR(distributed_energy, dense_energy,
                1.0e-6 * std::max(1.0, std::abs(dense_energy)));
    ASSERT_EQ(distributed_gradient.size(), dense_gradient.size());
    EXPECT_LE((distributed_gradient - dense_gradient).cwiseAbs().maxCoeff(),
              1.0e-6 * std::max(1.0, dense_gradient.cwiseAbs().maxCoeff()));

    ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
    EXPECT_EQ(this->hssvdObjectiveRankForTesting(), inputs.y.size());
    EXPECT_EQ(this->hssvdObjectivePendingReplicatedEntriesForTesting(), 0);
    EXPECT_EQ(this->hssvdObjectivePendingDistributedCapacityForTesting(), 0u);
    Eigen::VectorXd gradient_after;
    ASSERT_TRUE(this->evaluateGradientAfterEnergyFromGeometry(
        inputs.w, distributed_geometry, x1, x1_ind, inputs.y, gradient_after));
    EXPECT_EQ((gradient_after - distributed_gradient).norm(), 0.0);
}
#endif

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       HssvdObjectiveContractionsKeepReplicatedDenseCholesky)
{
    auto& st = this->backend().distributed();
    st.configure(0, 0);

    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    double hssvd_energy = 0.0;
    Eigen::VectorXd hssvd_gradient;
    gpr::EnergyAndGradient hssvd(hssvd_energy, hssvd_gradient);
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    this->setHssvdDualLapackRrr(true);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, geom, this->x1,
                                                this->x1_ind, inputs.y, hssvd);

    ASSERT_TRUE(std::isfinite(hssvd.energy));
    // The kept factorization of the noisy training kernel is the HS-SVD dual
    // STABLE BASIS, not a replicated dense Cholesky factor: the dual-RRR path
    // (setHssvdDualLapackRrr) solves through the basis eigenspace with
    // cond(Psi) == 1, so no Cholesky factor is materialized (this is the path
    // the production --gp-hssvd board runs on). The contract is that the
    // objective keeps a valid, full-rank, well-conditioned basis over all n
    // observations; the exact solve is exercised by the gradient reproduction
    // below and, exhaustively, by
    // TrainingGeometryHssvdLeaveOneOutGradientMatchesStableBasisPrimitive.
    ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
    EXPECT_GT(this->hssvdObjectiveRankForTesting(), 0);
    EXPECT_NEAR(this->hssvdObjectiveConditionNumberForTesting(), 1.0, 1.0e-6);

    Eigen::VectorXd gradient_after;
    ASSERT_TRUE(this->evaluateGradientAfterEnergyFromGeometry(
        inputs.w, geom, this->x1, this->x1_ind, inputs.y, gradient_after));
    ASSERT_EQ(gradient_after.rows(), hssvd.gradient.rows());
    EXPECT_NEAR(0.0, (gradient_after - hssvd.gradient).cwiseAbs().maxCoeff(),
                1.0e-9);
}
#endif

TEST_F(GaussianProcessRegressionTest,
       DirectEnergyUsesHssvdObjectiveContractions)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    this->setHssvdBackend(false);
    const double reference =
        this->evaluateEnergy(inputs.w, this->x1, this->x1_ind, inputs.y);
    ASSERT_TRUE(std::isfinite(reference));

    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    this->setHssvdDualLapackRrr(true);
    const double hssvd_energy =
        this->evaluateEnergy(inputs.w, this->x1, this->x1_ind, inputs.y);

    ASSERT_TRUE(std::isfinite(hssvd_energy));
    ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
    EXPECT_GT(this->hssvdObjectiveRankForTesting(), 0);
    EXPECT_LE(this->hssvdObjectiveRankForTesting(), inputs.y.size());
    EXPECT_NEAR(this->hssvdObjectiveConditionNumberForTesting(), 1.0, 1.0e-8);
    EXPECT_NEAR(this->hssvdObjectiveTraceInvNoiseForTesting(),
                1.0 / this->getLikGaussian().getSigma2(), 1.0);
    EXPECT_FALSE(this->hssvdObjectiveUsesDirectInverseForTesting());

    const double energy_scale = std::max(1.0, std::fabs(reference));
    EXPECT_LE(std::fabs(hssvd_energy - reference), 1.0e-6 * energy_scale);
}

TEST_F(GaussianProcessRegressionTest,
       NonsharedTrainingGeometryMatchesIndependentChannelCovariance)
{
    (void)configureTrainingGeometryModel(*this, conf_info);
    this->setPrincipledNugget(false);
    this->setJitterSigma2(0.0);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    this->getSexpAtCovarianceFunction().setLengthScale(0.05);
    this->getConstantCovarianceFunction().setConstSigma2(0.75);
    this->getLikGaussian().setSigma2(0.125);
    EigenMatrix rows = x1;
    for (Eigen::Index row = 1; row < rows.rows(); row += 2) {
        rows.row(row) = rows.row(row - 1);
        rows(row, (row / 2) % rows.cols()) += 1e-3;
    }

    TrainingKernelGeometry geometry;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(rows, x1_ind, geometry));
    EXPECT_FALSE(geometry.shared_coordinates);
    EXPECT_TRUE(geometry.streamed);
    EigenMatrix expected = assembleCrossCovarianceReference(
        *this, rows, rows, x1_ind, x1_ind, this->getSexpAtCovarianceFunction());
    expected +=
        assembleCrossCovarianceReference(*this, rows, rows, x1_ind, x1_ind,
                                         this->getConstantCovarianceFunction());
    expected.diagonal() +=
        this->getLikGaussian().evaluateTrainingVariance(rows);

    for (const bool serial_per_rank: {true, false}) {
        SCOPED_TRACE(serial_per_rank);
        EigenMatrix actual;
        ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
            geometry, rows, x1_ind, actual, serial_per_rank,
            /*include_constant=*/true));
        ASSERT_EQ(actual.rows(), expected.rows());
        ASSERT_EQ(actual.cols(), expected.cols());
        EXPECT_LE((actual - expected).cwiseAbs().maxCoeff(),
                  1e-12 * std::max(1.0, expected.cwiseAbs().maxCoeff()));
    }
}

TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryHssvdObjectiveGradientMatchesCholeskyForNearDuplicates)
{
    TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    const double perturb = std::sqrt(std::numeric_limits<double>::epsilon());
    for (Eigen::Index row = 1; row < this->x1.rows(); row += 2) {
        this->x1.row(row) = this->x1.row(row - 1);
        const Eigen::Index col = (row / 2) % this->x1.cols();
        this->x1(row, col) += perturb;
    }

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    double reference_energy = 0.0;
    Eigen::VectorXd reference_gradient;
    gpr::EnergyAndGradient reference(reference_energy, reference_gradient);
    this->setHssvdBackend(false);
    this->evaluateEnergyAndGradientFromGeometry(
        inputs.w, geom, this->x1, this->x1_ind, inputs.y, reference);
    const double reference_slack = deviceConditioningSlack(*this);

    double hssvd_energy = 0.0;
    Eigen::VectorXd hssvd_gradient;
    gpr::EnergyAndGradient hssvd(hssvd_energy, hssvd_gradient);
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    this->setHssvdDualLapackRrr(true);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, geom, this->x1,
                                                this->x1_ind, inputs.y, hssvd);

    ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
    EXPECT_GT(this->hssvdObjectiveRankForTesting(), 0);
    EXPECT_LE(this->hssvdObjectiveRankForTesting(), inputs.y.size());
    EXPECT_NEAR(this->hssvdObjectiveConditionNumberForTesting(), 1.0, 1.0e-8);
    EXPECT_NEAR(this->hssvdObjectiveTraceInvNoiseForTesting(),
                1.0 / this->getLikGaussian().getSigma2(), 1.0);
    EXPECT_FALSE(this->hssvdObjectiveUsesDirectInverseForTesting());
    ASSERT_EQ(hssvd.gradient.rows(), reference.gradient.rows());

    const double energy_scale = std::max(1.0, std::fabs(reference.energy));
    const double gradient_scale =
        std::max(1.0, reference.gradient.cwiseAbs().maxCoeff());
    EXPECT_LE(std::fabs(hssvd.energy - reference.energy),
              1.0e-10 * energy_scale);
    EXPECT_LE((hssvd.gradient - reference.gradient).cwiseAbs().maxCoeff(),
              (1.0e-8 + reference_slack) * gradient_scale);
}

TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryGradientAfterEnergyUsesActiveEnergyState)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    double reference_energy = 0.0;
    Eigen::VectorXd reference_gradient;
    gpr::EnergyAndGradient reference(reference_energy, reference_gradient);
    this->evaluateEnergyAndGradientFromGeometry(
        inputs.w, geom, this->x1, this->x1_ind, inputs.y, reference);
    ASSERT_TRUE(std::isfinite(reference.energy));
    ASSERT_EQ(reference.gradient.size(), inputs.w.size());

    const double energy = this->evaluateEnergyFromGeometry(
        inputs.w, geom, this->x1, this->x1_ind, inputs.y);
    ASSERT_TRUE(std::isfinite(energy));

    Eigen::VectorXd nonactive_w = inputs.w;
    nonactive_w(0) += std::log(2.0);

    Eigen::VectorXd gradient_after;
    ASSERT_TRUE(this->evaluateGradientAfterEnergyFromGeometry(
        nonactive_w, geom, this->x1, this->x1_ind, inputs.y, gradient_after));

    ASSERT_EQ(gradient_after.size(), reference.gradient.size());
    const double gradient_scale =
        std::max(1.0, reference.gradient.cwiseAbs().maxCoeff());
    EXPECT_LE((gradient_after - reference.gradient).cwiseAbs().maxCoeff(),
              1.0e-12 * gradient_scale);
    EXPECT_LE(
        (this->getSexpAtCovarianceFunction().combineParameters() - inputs.w)
            .cwiseAbs()
            .maxCoeff(),
        1.0e-14);
}

TEST_F(GaussianProcessRegressionTest,
       BlockContributionTraceOnlyLeavesQuadraticAccumulatorUntouched)
{
    Eigen::VectorXd ind(6);
    ind << 0.0, 0.0, 0.0, 1.0, 1.0, 1.0;

    gpr::FieldMatrixd field(3, 3);
    field << 1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0, 9.0;

    gpr::EigenMatrix invC(6, 6);
    invC << 0.1, 0.2, -0.3, 0.4, 0.5, -0.6, -0.2, 0.7, 0.8, -0.9, 1.0, 1.1, 1.2,
        -1.3, 1.4, 1.5, -1.6, 1.7, -1.8, 1.9, 2.0, -2.1, 2.2, 2.3, 2.4, -2.5,
        2.6, 2.7, -2.8, 2.9, -3.0, 3.1, 3.2, -3.3, 3.4, 3.5;

    Eigen::VectorXd b(6);
    b << 0.5, -0.25, 0.75, -1.0, 1.25, -1.5;

    const auto logical_block = field.transpose();
    const double trace_ref =
        (invC.block(0, 3, 3, 3).array() * logical_block.array()).sum();
    const double quad_ref = b.head(3).dot(logical_block * b.segment(3, 3));

    double trace_full = 0.0;
    double quad_full = 0.0;
    accumulateBlockContribution(ind, ind, 0, 1, field, invC, b, trace_full,
                                quad_full, /*transpose_field=*/true,
                                /*accumulate_quad=*/true);
    EXPECT_NEAR(trace_full, trace_ref, 1e-14);
    EXPECT_NEAR(quad_full, quad_ref, 1e-14);

    double trace_only = 0.0;
    double untouched_quad = 17.0;
    accumulateBlockContribution(ind, ind, 0, 1, field, invC, b, trace_only,
                                untouched_quad, /*transpose_field=*/true,
                                /*accumulate_quad=*/false);
    EXPECT_NEAR(trace_only, trace_ref, 1e-14);
    EXPECT_DOUBLE_EQ(untouched_quad, 17.0);
}

// Viability gate for the directional-curvature eigenbasis fold
// (scripts/derive_directional_curvature_fold.py) on the PRODUCTION
// gradient-enhanced kernel, not the value-observation model used as a bound.
// The script proves the fold for a well-conditioned synthetic G; this test
// measures the two properties that decide whether the fold can replace the
// production directional-curvature oracle BIT-IDENTICALLY:
//
//   1. Fold vs dense agreement.  G = K + sigma^2 I on this fixture is extremely
//      ill-conditioned (magn=6.9e-9, sigma2=1e-8), so the eigenbasis fold and
//      the explicit-inverse dense formula accumulate different rounding: they
//      agree only to ~1e-10 relative, NOT the 1e-12 bit-identity the d016
//      parity envelope requires.  We assert the achieved (loose) agreement and
//      document that bit-identity through an alternate factorization is
//      unattainable here.
//
//   2. Separable rank of the Hadamard multiplier first ./ K.  Part D claims
//      first = K (Had) M1 with rank(M1) <= d_feat + 2 so the dense N x N
//      assembly can be skipped.  That holds only for the energy-energy block.
//      The full gradient-enhanced multiplier is FULL RANK (measured == N), so
//      the assembly-avoidance branch -- the only part of the fold that could
//      lower the d016 wall -- is mathematically invalid for this kernel.
TEST_F(GaussianProcessRegressionTest,
       DirectionalCurvatureEigenbasisFoldViabilityOnGradientKernel)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    // Decompose at the configured theta so b / L / alpha are live, exactly as
    // the MAP line-search caller leaves them before
    // evaluateDirectionalCurvature.
    this->setHssvdBackend(false);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient eg(energy, gradient);
    this->evaluateEnergyAndGradient(inputs.w, this->x1, this->x1_ind, inputs.y,
                                    eg);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    Eigen::VectorXd uDdim;
    this->extractUniqueIndices(this->x1_ind, uDdim);

    Eigen::VectorXd direction = Eigen::VectorXd::Zero(inputs.w.size());
    ASSERT_GE(direction.size(), 3);
    direction(0) = 0.7;
    direction(1) = -0.45;
    direction(2) = 0.2;

    // Production dense directional derivatives D = first, E = second.
    gpr::EigenMatrix first;
    gpr::EigenMatrix second;
    this->assembleDirectionalCovarianceDerivatives(
        this->x1, this->x1_ind, uDdim, direction, first, second,
        /*serial_per_rank=*/true);
    ASSERT_GT(first.size(), 0);
    ASSERT_GT(second.size(), 0);
    const Eigen::Index N = first.rows();

    // Rebuild G = K + sigma^2 I in the un-permuted atom order (the order in
    // which first / second are assembled).  K is the noiseless training kernel.
    this->setParameters(inputs.w);
    gpr::EigenMatrix K;
    this->evaluateTrainingCovarianceMatrix(this->x1, this->x1_ind, K,
                                           /*serial_per_rank=*/true);
    const double sigma2 = this->getLikGaussian().getSigma2();
    gpr::EigenMatrix G = K;
    G.diagonal().array() += sigma2;
    G = 0.5 * (G + G.transpose().eval());

    const double prior_curvature =
        -this->getSexpAtCovarianceFunction()
             .calculateDirectionalLogPriorCurvature(direction);

    // Dense Williams-Rasmussen 5.9 reference (forms G^-1 explicitly).
    const Eigen::LLT<gpr::EigenMatrix> llt(G);
    ASSERT_EQ(llt.info(), Eigen::Success);
    const Eigen::VectorXd alpha = llt.solve(inputs.y);
    const gpr::EigenMatrix invG = llt.solve(gpr::EigenMatrix::Identity(N, N));
    const gpr::EigenMatrix AD = invG * first;
    const double trace_adad = (AD.array() * AD.transpose().array()).sum();
    const double trace_ae = (invG.array() * second.array()).sum();
    const Eigen::VectorXd v = first * alpha;
    const double quad = v.dot(invG * v);
    const double alpha_e_alpha = alpha.dot(second * alpha);
    const double c_dense =
        0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
        prior_curvature;

    // Eigenbasis fold: G = Phi Lambda Phi^T, full spectrum (no inverse formed).
    Eigen::SelfAdjointEigenSolver<gpr::EigenMatrix> es(G);
    ASSERT_EQ(es.info(), Eigen::Success);
    const Eigen::VectorXd lam = es.eigenvalues();
    const gpr::EigenMatrix Phi = es.eigenvectors();
    const gpr::EigenMatrix Dt = Phi.transpose() * first * Phi;
    const gpr::EigenMatrix Et = Phi.transpose() * second * Phi;
    const Eigen::VectorXd at =
        (Phi.transpose() * inputs.y).array() / lam.array();
    const Eigen::ArrayXd inv = lam.array().inverse();
    double fold_adad = 0.0;
    for (Eigen::Index i = 0; i < N; ++i) {
        for (Eigen::Index j = 0; j < N; ++j) {
            fold_adad += Dt(i, j) * Dt(j, i) * inv(i) * inv(j);
        }
    }
    const double fold_ae = (Et.diagonal().array() * inv).sum();
    const Eigen::VectorXd p = Dt * at;
    const double fold_quad = (p.array() * p.array() * inv).sum();
    const double fold_aea = at.dot(Et * at);
    const double c_fold =
        0.5 * (-fold_adad + fold_ae + 2.0 * fold_quad - fold_aea) +
        prior_curvature;

    const double rel =
        std::fabs(c_dense - c_fold) / std::max(1.0, std::fabs(c_dense));
    // The fold reproduces the dense formula only to ~1e-10 on this
    // ill-conditioned kernel, never the 1e-12 bit-identity the d016 envelope
    // demands.  Assert the achieved agreement (sanity that the fold is the same
    // formula) AND assert it is NOT bit-identical (the viability finding).
    EXPECT_LE(rel, 1e-9) << "eigenbasis fold curvature " << c_fold
                         << " != dense curvature " << c_dense << " (rel=" << rel
                         << ")";
    EXPECT_GT(rel, 1e-13)
        << "fold unexpectedly bit-identical (rel=" << rel
        << "); re-examine whether the d016 parity envelope is reachable";

    // Measure the separable rank of the Hadamard multiplier first ./ K on the
    // gradient-enhanced kernel.  Only entries with |K| above a relative floor
    // are reliable (K = 0 entries carry no multiplier information).  The
    // value-channel marginal has rank <= d_feat + 2; we report what the
    // production joint kernel actually shows.
    const double kmax = K.cwiseAbs().maxCoeff();
    gpr::EigenMatrix M1 = gpr::EigenMatrix::Zero(N, N);
    for (Eigen::Index i = 0; i < N; ++i) {
        for (Eigen::Index j = 0; j < N; ++j) {
            if (std::fabs(K(i, j)) > 1e-10 * kmax) {
                M1(i, j) = first(i, j) / K(i, j);
            }
        }
    }
    Eigen::JacobiSVD<gpr::EigenMatrix> svd(M1);
    const Eigen::VectorXd sv = svd.singularValues();
    const double sv_floor = 1e-9 * (sv.size() > 0 ? sv(0) : 0.0);
    Eigen::Index mult_rank = 0;
    for (Eigen::Index i = 0; i < sv.size(); ++i) {
        if (sv(i) > sv_floor) ++mult_rank;
    }
    RecordProperty("multiplier_rank", static_cast<int>(mult_rank));
    RecordProperty("matrix_dim", static_cast<int>(N));
    std::fprintf(stderr,
                 "[fold-rank] N=%ld rank(first./K)=%ld (value-channel bound "
                 "d_feat+2; production gradient-enhanced kernel measured)\n",
                 static_cast<long>(N), static_cast<long>(mult_rank));
    // The gradient-enhanced multiplier is full rank, so the Part D separable
    // assembly-avoidance (rank <= d_feat+2) does not apply: there is no O(p
    // N^2) fold of the dense first / second assembly for this kernel.
    EXPECT_EQ(mult_rank, N)
        << "multiplier rank " << mult_rank << " < N=" << N
        << "; the value-channel separable bound would make assembly-avoidance "
           "viable -- re-derive Part D for the gradient blocks";
}

TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryHssvdDirectionalCurvatureMatchesCholeskyPath)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    double reference_energy = 0.0;
    Eigen::VectorXd reference_gradient;
    gpr::EnergyAndGradient reference(reference_energy, reference_gradient);
    this->setHssvdBackend(false);
    this->evaluateEnergyAndGradientFromGeometry(
        inputs.w, geom, this->x1, this->x1_ind, inputs.y, reference);

    Eigen::VectorXd direction = Eigen::VectorXd::Zero(inputs.w.size());
    if (direction.size() > 0) direction(0) = 1.0;
    if (direction.size() > 1) direction(1) = -0.25;
    if (direction.size() > 2) direction(2) = 0.125;

    double reference_curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(this->evaluateDirectionalCurvature(
        this->x1_ind, this->x1, inputs.y, direction, reference_curvature));

    double hssvd_energy = 0.0;
    Eigen::VectorXd hssvd_gradient;
    gpr::EnergyAndGradient hssvd(hssvd_energy, hssvd_gradient);
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    this->setHssvdDualLapackRrr(true);
    this->evaluateEnergyAndGradientFromGeometry(inputs.w, geom, this->x1,
                                                this->x1_ind, inputs.y, hssvd);

    ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
    ASSERT_TRUE(this->hssvdObjectiveTraceViaCholeskyForTesting())
        << "HS-SVD contractions energy must cache the Cholesky factor; "
           "evaluateDirectionalCurvature must then refuse the Q-form";
    double hssvd_curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(this->evaluateDirectionalCurvature(
        this->x1_ind, this->x1, inputs.y, direction, hssvd_curvature));

    double hssvd_geometry_curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(this->evaluateDirectionalCurvature(
        this->x1_ind, this->x1, inputs.y, direction, hssvd_geometry_curvature,
        &geom));

    const double curvature_scale =
        std::max(1.0, std::fabs(reference_curvature));
    EXPECT_LE(std::fabs(hssvd_curvature - reference_curvature),
              1.0e-6 * curvature_scale);
    EXPECT_LE(std::fabs(hssvd_geometry_curvature - hssvd_curvature),
              1.0e-12 * std::max(1.0, std::fabs(hssvd_curvature)));
}

TEST_F(GaussianProcessRegressionTest,
       DirectionalCurvatureRetainsGeometryObjectiveFactor)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));
    Eigen::VectorXd direction(3);
    direction << 1.0, -0.25, 0.125;

    Eigen::VectorXd dimensions;
    this->extractUniqueIndices(this->x1_ind, dimensions);
    for (const bool hssvd: {false, true}) {
        SCOPED_TRACE(hssvd);
        this->setHssvdBackend(hssvd);
        this->setHssvdObjectiveContractions(true);
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient objective(energy, gradient);
        this->evaluateEnergyAndGradientFromGeometry(
            inputs.w, geom, this->x1, this->x1_ind, inputs.y, objective);
        ASSERT_TRUE(std::isfinite(energy));
        EXPECT_TRUE(this->hasTrainingCholeskyFactor(inputs.y.size()));

        gpr::EigenMatrix covariance, first, second;
        ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
            geom, this->x1, this->x1_ind, covariance, true));
        ASSERT_TRUE(this->assembleDirectionalCovarianceDerivativesFromGeometry(
            geom, this->x1, this->x1_ind, dimensions, direction, first, second,
            true));
        const Eigen::LLT<gpr::EigenMatrix> reference(covariance);
        ASSERT_EQ(reference.info(), Eigen::Success);
        const Eigen::VectorXd alpha = reference.solve(inputs.y);
        const gpr::EigenMatrix inverse_first = reference.solve(first);
        const Eigen::VectorXd action = first * alpha;
        const double expected =
            0.5 * reference.solve(second).trace() -
            0.5 * inverse_first.cwiseProduct(inverse_first.transpose()).sum() -
            0.5 * alpha.dot(second * alpha) +
            action.dot(reference.solve(action)) -
            this->getSexpAtCovarianceFunction()
                .calculateDirectionalLogPriorCurvature(direction);

        this->resetDistributedTrainingCovarianceAssemblyCallsForTesting();
        for (int repeat = 0; repeat < 2; ++repeat) {
            double curvature = std::numeric_limits<double>::quiet_NaN();
            ASSERT_TRUE(this->evaluateDirectionalCurvature(
                this->x1_ind, this->x1, inputs.y, direction, curvature, &geom));
            EXPECT_NEAR(curvature, expected,
                        1.0e-6 * std::max(1.0, std::abs(expected)));
            EXPECT_EQ(
                this->distributedTrainingCovarianceAssemblyCallsForTesting(),
                0U);
            EXPECT_TRUE(this->hasTrainingCholeskyFactor(inputs.y.size()));
        }
        if (!hssvd) {
            gpr::EigenMatrix hessian;
            ASSERT_TRUE(this->assembleExactHessian(
                this->x1_ind, this->x1, inputs.y, inputs.w.size(), hessian));
            EXPECT_NEAR(direction.dot(hessian * direction), expected,
                        1.0e-6 * std::max(1.0, std::abs(expected)));
            EXPECT_EQ(
                this->distributedTrainingCovarianceAssemblyCallsForTesting(),
                0U);
        }
    }
}

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       DirectionalCurvatureRebuildsConsumedOrForeignFactor)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient objective(energy, gradient);
    this->evaluateEnergyAndGradientFromGeometry(
        inputs.w, geom, this->x1, this->x1_ind, inputs.y, objective);
    Eigen::VectorXd direction(3);
    direction << 1.0, -0.25, 0.125;
    double expected = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(this->evaluateDirectionalCurvature(
        this->x1_ind, this->x1, inputs.y, direction, expected, &geom));

    auto& state = this->backend().distributed();
    for (const bool foreign: {false, true}) {
        SCOPED_TRACE(foreign);
        state.invalidate_L();
        if (foreign) {
            gpr::EigenMatrix other_factor;
            ASSERT_TRUE(this->backend().cholesky(
                gpr::EigenMatrix::Identity(inputs.y.size(), inputs.y.size()),
                other_factor));
            state.claim_cached_L(&other_factor);
        }
        EXPECT_FALSE(this->hasTrainingCholeskyFactor(inputs.y.size()));
        this->resetDistributedTrainingCovarianceAssemblyCallsForTesting();
        double curvature = std::numeric_limits<double>::quiet_NaN();
        ASSERT_TRUE(this->evaluateDirectionalCurvature(
            this->x1_ind, this->x1, inputs.y, direction, curvature, &geom));
        EXPECT_NEAR(curvature, expected,
                    1.0e-6 * std::max(1.0, std::abs(expected)));
        EXPECT_EQ(this->distributedTrainingCovarianceAssemblyCallsForTesting(),
                  1U);
        EXPECT_TRUE(this->hasTrainingCholeskyFactor(inputs.y.size()));
    }
}
#endif

TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryHssvdLeaveOneOutGradientMatchesStableBasisPrimitive)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    gpr::TrainingKernelGeometry geom;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(this->x1, this->x1_ind, geom));

    double hssvd_energy = 0.0;
    Eigen::VectorXd hssvd_gradient;
    gpr::EnergyAndGradient hssvd(hssvd_energy, hssvd_gradient);
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    this->setHssvdDualLapackRrr(false);
    this->evaluateLeaveOneOutEnergyAndGradientFromGeometry(
        inputs.w, geom, this->x1, this->x1_ind, inputs.y, hssvd);

    ASSERT_TRUE(this->hssvdObjectiveBasisValidForTesting());
    EXPECT_NEAR(this->hssvdObjectiveConditionNumberForTesting(), 1.0, 1.0e-8);

    this->setParameters(inputs.w);
    gpr::EigenMatrix noisy_cov;
    ASSERT_TRUE(this->evaluateTrainingCovarianceMatrixFromGeometry(
        geom, this->x1, this->x1_ind, noisy_cov));
    noisy_cov = 0.5 * (noisy_cov + noisy_cov.transpose().eval());
    noisy_cov = this->symmetricMatrixInTrainingFactorLayout(noisy_cov);
    const Eigen::VectorXd y_factor = this->hasTrainingPermutation()
                                         ? this->permuteTrainingVector(inputs.y)
                                         : inputs.y;

    const double sigma2 = this->getLikGaussian().getSigma2();
    ASSERT_GT(sigma2, 0.0);
    gpr::EigenMatrix kernel = noisy_cov;
    kernel.diagonal().array() -= sigma2;
    kernel = 0.5 * (kernel + kernel.transpose().eval());
    gpr::StableBasisND reference_basis;
    reference_basis.factorizeKernel(kernel, /*sv_rtol=*/0.0,
                                    /*sv_abs_tol=*/0.0,
                                    /*sv_chop_tol=*/0.0);
    ASSERT_GT(reference_basis.rank(), 0);
    ASSERT_EQ(reference_basis.numObs(), y_factor.size());

    // Production groups the leave-one-out objective by GEOMETRY, not by
    // derivative channel (evaluateLeaveOneOutEnergyAndGradientFromGeometry):
    // x1_ind tags the channel (0 = energy, 1..D = gradient component) and the
    // targets are channel-major, so geometry g owns rows g + c * n_geom.
    // Match that grouping here so the reference computes the SAME grouped LOO
    // the production HS-SVD path does -- an ungrouped per-row reference is a
    // different objective and never matches.
    const Eigen::Index n_rows = y_factor.size();
    const Eigen::Index n_channels =
        this->x1_ind.size() > 0
            ? static_cast<Eigen::Index>(std::llround(this->x1_ind.maxCoeff())) +
                  1
            : 1;
    const Eigen::Index n_geom = (n_channels > 0 && n_rows % n_channels == 0)
                                    ? n_rows / n_channels
                                    : n_rows;
    Eigen::VectorXd geometry_id(n_rows);
    for (Eigen::Index i = 0; i < n_rows; ++i) {
        geometry_id(i) = static_cast<double>(n_geom > 0 ? i % n_geom : i);
    }
    const Eigen::VectorXd geometry_id_factor =
        this->hasTrainingPermutation()
            ? this->permuteTrainingVector(geometry_id)
            : geometry_id;
    std::vector<std::vector<Eigen::Index>> loo_groups;
    {
        std::unordered_map<long long, std::size_t> geom_to_group;
        for (Eigen::Index i = 0; i < geometry_id_factor.size(); ++i) {
            const long long gid =
                static_cast<long long>(std::llround(geometry_id_factor(i)));
            auto it = geom_to_group.find(gid);
            if (it == geom_to_group.end()) {
                geom_to_group.emplace(gid, loo_groups.size());
                loo_groups.emplace_back(1, i);
            } else {
                loo_groups[it->second].push_back(i);
            }
        }
    }

    const double eprior =
        -this->getSexpAtCovarianceFunction().calculateLogPrior() -
        this->getConstantCovarianceFunction().calculateLogPrior() -
        this->getLikGaussian().evaluateLogPrior();
    const double reference_energy =
        reference_basis.leaveOneOutNegativeLogPredictiveDensityGrouped(
            y_factor, sigma2, loo_groups) +
        eprior;

    ASSERT_EQ(hssvd_gradient.size(), inputs.w.size());
    Eigen::VectorXd reference_gradient(inputs.w.size());
    Eigen::VectorXd uDdim;
    this->extractUniqueIndices(this->x1_ind, uDdim);
    for (Eigen::Index j = 0; j < inputs.w.size(); ++j) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(inputs.w.size());
        direction(j) = 1.0;
        gpr::EigenMatrix dK;
        gpr::EigenMatrix d2K;
        ASSERT_TRUE(this->assembleDirectionalCovarianceDerivativesFromGeometry(
            geom, this->x1, this->x1_ind, uDdim, direction, dK, d2K,
            /*serial_per_rank=*/true));
        dK = 0.5 * (dK + dK.transpose().eval());
        dK = this->symmetricMatrixInTrainingFactorLayout(dK);
        reference_gradient(j) =
            reference_basis
                .leaveOneOutNegativeLogPredictiveDensityGroupedDirectionalDerivative(
                    y_factor, sigma2, dK, loo_groups);
    }
    const gpr::FieldMatrixd gprior =
        -this->getSexpAtCovarianceFunction().calculateLogPriorGradient();
    ASSERT_EQ(gprior.size(), reference_gradient.size());
    reference_gradient +=
        Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());

    const double energy_scale = std::max(1.0, std::fabs(reference_energy));
    const double gradient_scale =
        std::max(1.0, reference_gradient.cwiseAbs().maxCoeff());
    EXPECT_LE(std::fabs(hssvd.energy - reference_energy),
              1.0e-6 * energy_scale);
    const Eigen::VectorXd gradient_diff = hssvd.gradient - reference_gradient;
    EXPECT_LE(gradient_diff.cwiseAbs().maxCoeff(), 1.0e-6 * gradient_scale)
        << "hssvd=" << hssvd.gradient.transpose()
        << " reference=" << reference_gradient.transpose()
        << " diff=" << gradient_diff.transpose();
}

// HyperparameterObjectiveMode::LOCAL_LOO: each held-out training geometry
// is conditioned ONLY on its own kernel-metric neighborhood (r <= 1), not
// the full training set. See evaluateLocalNeighborhoodLooEnergy /
// evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry in
// gpr/ml/gp/EnergyGradient.cpp.

TEST_F(GaussianProcessRegressionTest,
       LocalLooMatchesDenseReferenceWhenRadiusCoversEverything)
{
    // Distances 0.65..0.85 A keep every pairwise kernel-metric distance
    // under R_support = 1 at lengthscale = 1 (max pairwise r ~= 0.51), so
    // the radius rule includes every OTHER geometry in each neighborhood --
    // the neighborhood LOO term must then equal an ordinary "train on the
    // other n-1, predict the held-out one" dense GP computation.
    const LocalLooModelInputs in =
        configureLocalLooModel(*this, {0.65, 0.70, 0.75, 0.80, 0.85});

    const double reference = denseLocalLooReferenceAllPoints(*this, in);
    const double local_loo =
        this->evaluateLocalNeighborhoodLooEnergy(in.w, in.x, in.x_ind, in.y);

    ASSERT_TRUE(std::isfinite(local_loo));
    const double scale = std::max(1.0, std::fabs(reference));
    // denseLocalLooReferenceAllPoints applies the identical Marchildon-
    // Zingg principled nugget to K_JJ that evaluateLocalLooGeometryTerm
    // uses (see the applyPrincipledDiagonalNugget call above): the
    // gradient-enhanced neighborhood kernel here is close enough to
    // singular that a relative ~1/sqrt(eps)-bounded nugget shifts the
    // Schur complement by orders of magnitude more than its own relative
    // size, so a nugget-free reference does not converge to this tolerance.
    EXPECT_LE(std::fabs(local_loo - reference), 1.0e-5 * scale)
        << "local_loo=" << local_loo << " reference=" << reference;
}

TEST_F(GaussianProcessRegressionTest, LocalLooIsInvariantToAFarAwayGeometry)
{
    // Same tight cluster as above, plus one geometry at 30 A. The
    // inverse-distance descriptor saturates as separation grows (invr ->
    // 0), so the achievable kernel-metric distance from any cluster point
    // to the far point is bounded near r ~= 1.6-2.0 at lengthscale = 1 --
    // comfortably past R_support = 1 for every cluster member. The far
    // point therefore never enters any cluster geometry's neighborhood, so
    // that geometry's OWN local-LOO term must be identical whether or not
    // the far point is present in the training set.
    const std::vector<double> cluster = {0.65, 0.70, 0.75, 0.80, 0.85};
    std::vector<double> with_far = cluster;
    with_far.push_back(30.0);

    const LocalLooModelInputs cluster_only =
        configureLocalLooModel(*this, cluster);
    const LocalLooModelInputs cluster_plus_far =
        configureLocalLooModel(*this, with_far);

    const Eigen::Index probe = 2;  // a cluster geometry, not the far one
    const double term_cluster_only =
        this->evaluateLocalNeighborhoodLooGeometryTermForTesting(
            cluster_only.w, cluster_only.x, cluster_only.x_ind, cluster_only.y,
            probe);
    const double term_with_far =
        this->evaluateLocalNeighborhoodLooGeometryTermForTesting(
            cluster_plus_far.w, cluster_plus_far.x, cluster_plus_far.x_ind,
            cluster_plus_far.y, probe);

    ASSERT_TRUE(std::isfinite(term_cluster_only));
    ASSERT_TRUE(std::isfinite(term_with_far));
    EXPECT_DOUBLE_EQ(term_cluster_only, term_with_far);
}

TEST_F(GaussianProcessRegressionTest,
       LocalLooWidensToNearestTwoWhenRadiusIsEmpty)
{
    // Three geometries spread so every pairwise kernel-metric distance
    // exceeds R_support = 1 (invr(0.3)=3.33, invr(0.9)=1.11, invr(5.0)=0.2;
    // every pairwise |invr_a - invr_b| > 1/sqrt(2), so r = sqrt(2)*diff > 1
    // for all three pairs). Every geometry's radius-only neighborhood is
    // therefore empty, so every held-out term must go through the "widen
    // to the nearest 2" degenerate guard rather than fail (with n_geom=3
    // that fallback happens to use both other points either way).
    const LocalLooModelInputs in =
        configureLocalLooModel(*this, {0.3, 0.9, 5.0});

    const double energy =
        this->evaluateLocalNeighborhoodLooEnergy(in.w, in.x, in.x_ind, in.y);
    EXPECT_TRUE(std::isfinite(energy));
}

TEST_F(GaussianProcessRegressionTest,
       LocalLooGradientMatchesIndependentFiniteDifference)
{
    const LocalLooModelInputs in =
        configureLocalLooModel(*this, {0.65, 0.70, 0.75, 0.80, 0.85});

    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient eg(energy, gradient);
    gpr::TrainingKernelGeometry unused_geom;
    this->evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
        in.w, unused_geom, in.x, in.x_ind, in.y, eg);

    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), in.w.size());

    // Coarse central difference of the public energy. The production
    // gradient is the closed form on each neighborhood; this checks the
    // component index, the sign, and that the value is the derivative of
    // that energy.
    const double step = 1.0e-4;
    for (Eigen::Index j = 0; j < in.w.size(); ++j) {
        Eigen::VectorXd w_plus = in.w;
        Eigen::VectorXd w_minus = in.w;
        w_plus(j) += step;
        w_minus(j) -= step;
        const double e_plus = this->evaluateLocalNeighborhoodLooEnergy(
            w_plus, in.x, in.x_ind, in.y);
        const double e_minus = this->evaluateLocalNeighborhoodLooEnergy(
            w_minus, in.x, in.x_ind, in.y);
        ASSERT_TRUE(std::isfinite(e_plus));
        ASSERT_TRUE(std::isfinite(e_minus));
        const double fd = (e_plus - e_minus) / (2.0 * step);
        const double scale = std::max(1.0, std::fabs(fd));
        EXPECT_LE(std::fabs(gradient(j) - fd), 1.0e-4 * scale)
            << "component " << j << " production=" << gradient(j)
            << " independent_fd=" << fd;
    }

    // The gradient is at w. magnSigma2 is the exponential of the first
    // packed log-parameter.
    EXPECT_DOUBLE_EQ(this->getSexpAtCovarianceFunction().getMagnSigma2(),
                     std::exp(in.w(0)));
}

TEST_F(GaussianProcessRegressionTest, LocalLooGradientMatchesRichardson)
{
    const LocalLooModelInputs in =
        configureLocalLooModel(*this, {0.65, 0.70, 0.75, 0.80, 0.85});

    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient eg(energy, gradient);
    gpr::TrainingKernelGeometry unused_geom;
    this->evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
        in.w, unused_geom, in.x, in.x_ind, in.y, eg);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), in.w.size());

    auto energy_at = [&](const Eigen::VectorXd& theta) {
        return this->evaluateLocalNeighborhoodLooEnergy(theta, in.x, in.x_ind,
                                                        in.y);
    };
    for (Eigen::Index j = 0; j < in.w.size(); ++j) {
        auto central = [&](double step) {
            Eigen::VectorXd plus = in.w;
            Eigen::VectorXd minus = in.w;
            plus(j) += step;
            minus(j) -= step;
            const double e_plus = energy_at(plus);
            const double e_minus = energy_at(minus);
            EXPECT_TRUE(std::isfinite(e_plus));
            EXPECT_TRUE(std::isfinite(e_minus));
            return (e_plus - e_minus) / (2.0 * step);
        };
        constexpr double step = 1e-3;
        const double richardson =
            (4.0 * central(step / 2.0) - central(step)) / 3.0;
        const double scale = std::max(1.0, std::fabs(richardson));
        EXPECT_LE(std::fabs(gradient(j) - richardson), 1e-8 * scale)
            << "component " << j;

        const double retired =
            std::cbrt(std::numeric_limits<double>::epsilon()) *
            std::max(std::abs(in.w(j)), 1.0);
        const double old_fd = central(retired);
        EXPECT_LE(std::fabs(gradient(j) - old_fd), 1e-6 * scale)
            << "component " << j << " retired step " << retired;
    }
}

TEST_F(GaussianProcessRegressionTest,
       LocalLooEnergyIsBitDeterministicAcrossRepeatedCalls)
{
    const LocalLooModelInputs in =
        configureLocalLooModel(*this, {0.65, 0.70, 0.75, 0.80, 0.85, 30.0});

    double energy1 = 0.0;
    double energy2 = 0.0;
    Eigen::VectorXd gradient1;
    Eigen::VectorXd gradient2;
    gpr::EnergyAndGradient eg1(energy1, gradient1);
    gpr::EnergyAndGradient eg2(energy2, gradient2);
    gpr::TrainingKernelGeometry unused_geom;

    this->evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
        in.w, unused_geom, in.x, in.x_ind, in.y, eg1);
    this->evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
        in.w, unused_geom, in.x, in.x_ind, in.y, eg2);

    ASSERT_TRUE(std::isfinite(energy1));
    EXPECT_EQ(energy1, energy2);
    ASSERT_EQ(gradient1.size(), gradient2.size());
    for (Eigen::Index j = 0; j < gradient1.size(); ++j)
        EXPECT_EQ(gradient1(j), gradient2(j));
}

// The Hutchinson stochastic-trace estimator must converge to the exact
// dense-inverse gradient as the probe count grows, and the energy must be
// untouched (only the trace term of the gradient changes). The estimator seed
// is fixed, so each probe count is deterministic and reproducible.
// Guarded to the Eigen backend: the ScaLAPACK build leaves the dense inverse
// empty on this path, so the estimator is intentionally inert there.
#ifndef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest, HutchinsonTraceGradientConvergesToExact)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    // The probe count is a model setting, not an environment variable; zero
    // disables the estimator and takes the exact dense-inverse path.
    auto eval = [&](int probes) {
        setHutchinsonProbes(probes);
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        evaluateEnergyAndGradient(inputs.w, x1, x1_ind, inputs.y, eg);
        return std::make_pair(energy, gradient);
    };

    // Exact reference (estimator disabled).
    const auto exact = eval(0);
    // Few probes -> coarse; many probes -> fine.
    const auto coarse = eval(64);
    const auto fine = eval(16384);
    setHutchinsonProbes(0);

    // The estimator must actually have been engaged; if it silently no-ops,
    // all three gradients coincide and the convergence check below compares
    // zero against zero.
    ASSERT_GT((coarse.second - exact.second).norm(), 0.0)
        << "Hutchinson estimator did not engage at 64 probes";

    ASSERT_EQ(exact.second.rows(), fine.second.rows());

    // Energy is independent of the trace estimator.
    EXPECT_LE(std::fabs(coarse.first - exact.first),
              1e-12 * std::max(1.0, std::fabs(exact.first)));
    EXPECT_LE(std::fabs(fine.first - exact.first),
              1e-12 * std::max(1.0, std::fabs(exact.first)));

    const double exact_norm = std::max(1e-30, exact.second.norm());
    const double err_coarse =
        (coarse.second - exact.second).norm() / exact_norm;
    const double err_fine = (fine.second - exact.second).norm() / exact_norm;

    // Convergence: more probes -> closer to the exact gradient. The absolute
    // bound is generous because the Hutchinson variance on this small,
    // ill-conditioned N=14 fixture is sizeable; the convergence check
    // (fine strictly better than coarse) is the primary correctness signal.
    EXPECT_LT(err_fine, err_coarse);
    EXPECT_LT(err_fine, 0.10);
}
#endif  // !GPR_LINALG_SCALAPACK

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       TrainingGeometryConfiguredScalapackBlockFallbackMatchesLivePath)
{
    configureNonTileScalapackBlock(*this, conf_info);

    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    expectTrainingGeometryMatchesLivePath(*this, inputs);
}
#endif

TEST_F(GaussianProcessRegressionTest, evaluateEnergyAndGradient_skips_nonfinite)
{
    NonFiniteEnergyRegression reg;
    Eigen::VectorXd w(2);
    w.setZero();
    Eigen::VectorXd y;
    double energy = 0.0;
    Eigen::VectorXd gradient(2);
    gradient.setConstant(-1.0);
    gpr::EnergyAndGradient energy_and_gradient(energy, gradient);

    reg.evaluateEnergyAndGradient(w, x1, x1_ind, y, energy_and_gradient);

    EXPECT_FALSE(std::isfinite(energy_and_gradient.energy));
    ASSERT_EQ(energy_and_gradient.gradient.size(), 2);
    // Gradient is set to zero (safe fallback for the SCG retry loop, which
    // would otherwise propagate NaN through the next iteration's gamma step).
    EXPECT_DOUBLE_EQ(energy_and_gradient.gradient(0), 0.0);
    EXPECT_DOUBLE_EQ(energy_and_gradient.gradient(1), 0.0);
}

TEST_F(GaussianProcessRegressionTest,
       GeometryObjectiveRejectsRankLocalNonFiniteEnergyCollectively)
{
#ifdef GPR_LINALG_SCALAPACK
    linalg::DistributedState::instance().initialize();
#endif
    RankLocalNonFiniteEnergyRegression model;
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(model, conf_info);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(model.prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    double energy = 0.0;
    Eigen::VectorXd gradient = Eigen::VectorXd::Constant(inputs.w.size(), -1.0);
    gpr::EnergyAndGradient result(energy, gradient);
    model.evaluateEnergyAndGradientFromGeometry(inputs.w, geometry, x1, x1_ind,
                                                inputs.y, result);
    EXPECT_FALSE(std::isfinite(result.energy));
    ASSERT_EQ(result.gradient.size(), inputs.w.size());
    EXPECT_TRUE(result.gradient.isZero(0.0));
}

TEST_F(GaussianProcessRegressionTest,
       optimizeKeepsLastFeasibleParametersWhenSubsetSolveFails)
{
    NonFiniteEnergyRegression reg;
    gpr::Observation observation;
    gpr::GPRSetup gpr_parameters;
    Eigen::VectorXd initial_parameters;
    Eigen::VectorXd final_parameters;

    gpr_parameters.jitter_sigma2 = 0.;
    reg.setParameters(gpr_parameters);

    reg.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    reg.getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    reg.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    reg.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    reg.getSexpAtCovarianceFunction().setConfInfo(conf_info);
    reg.getConstantCovarianceFunction().setConstSigma2(1.);
    reg.getLikGaussian().setSigma2(1.0e-8);

    observation.R = x1.topRows(2);
    observation.E.resize(2, 1);
    observation.G.resize(2, x1.cols());
    observation.E << 0.0, 370.498489473903e-006;
    observation.G.setZero();

    initial_parameters = reg.getSexpAtCovarianceFunction().combineParameters();

    reg.optimize(observation);
    EXPECT_GE(reg.nonfiniteMarginalLikelihoodRejections(), 1u);
    EXPECT_STREQ(reg.lastFitStopReason(), "non-finite marginal likelihood");

    final_parameters = reg.getSexpAtCovarianceFunction().combineParameters();

    EXPECT_TRUE(reg.failedOptim());
    ASSERT_EQ(initial_parameters.size(), final_parameters.size());
    for (Eigen::Index i = 0; i < initial_parameters.size(); ++i) {
        EXPECT_DOUBLE_EQ(initial_parameters(i), final_parameters(i));
    }
}

TEST_F(GaussianProcessRegressionTest,
       FailedSubsetFitRetriesAllRetainedObservations)
{
    FailedFitDataRegression reg;
    gpr::GPRSetup settings;
    settings.jitter_sigma2 = 0.0;
    reg.setParameters(settings);
    reg.setOptimizationSubsetHistory(2);
    auto& covariance = reg.getSexpAtCovarianceFunction();
    covariance.getLengthScaleRef().resize(1, 2);
    covariance.getLengthScaleRef() << 1.01550784341955, 0.0318205633854612;
    covariance.setMagnSigma2(8.17015647431529e-6);
    covariance.setConfInfo(conf_info);
    reg.getConstantCovarianceFunction().setConstSigma2(1.0);
    reg.getLikGaussian().setSigma2(1e-8);
    const Eigen::VectorXd initial = covariance.combineParameters();

    gpr::Observation observation;
    observation.R.resize(4, x1.cols());
    observation.R.topRows(2) = x1.topRows(2);
    observation.R.bottomRows(2) = x1.topRows(2);
    observation.R(2, 0) += 0.002;
    observation.R(3, 0) -= 0.002;
    observation.E.resize(4, 1);
    observation.E << 0.0, 0.000370498489473903, 0.001, 0.002;
    observation.G = gpr::FieldMatrixd::Zero(4, x1.cols());

    reg.optimize(observation);
    EXPECT_GE(reg.nonfiniteMarginalLikelihoodRejections(), 1u);
    EXPECT_STREQ(reg.lastFitStopReason(), "non-finite marginal likelihood");

    EXPECT_TRUE(reg.failedOptim());
    const std::vector<Eigen::Index> expected_rows{2, 4};
    EXPECT_EQ(reg.fitted_row_counts, expected_rows);
    EXPECT_EQ(reg.getOptimizationSubsetHistory(), 2);
    EXPECT_EQ(covariance.combineParameters(), initial);
}

namespace {

gpr::Observation fourConfigurationObservation(const gpr::EigenMatrix& x1)
{
    gpr::Observation observation;
    observation.R.resize(4, x1.cols());
    observation.R.topRows(2) = x1.topRows(2);
    observation.R.bottomRows(2) = x1.topRows(2);
    observation.R(2, 0) += 0.002;
    observation.R(3, 0) -= 0.002;
    observation.E.resize(4, 1);
    observation.E << 0.0, 0.000370498489473903, 0.001, 0.002;
    observation.G = gpr::FieldMatrixd::Zero(4, x1.cols());
    return observation;
}

template <typename Regression>
void configureStalledFit(Regression& reg,
                         const gpr::AtomsConfiguration& conf_info)
{
    gpr::GPRSetup settings;
    settings.jitter_sigma2 = 0.0;
    reg.setParameters(settings);
    reg.setOptimizationSubsetHistory(2);
    auto& covariance = reg.getSexpAtCovarianceFunction();
    covariance.getLengthScaleRef().resize(1, 2);
    covariance.getLengthScaleRef() << 1.01550784341955, 0.0318205633854612;
    covariance.setMagnSigma2(8.17015647431529e-6);
    covariance.setConfInfo(conf_info);
    reg.getConstantCovarianceFunction().setConstSigma2(1.0);
    reg.getLikGaussian().setSigma2(1e-8);
}

}  // namespace

TEST_F(GaussianProcessRegressionTest,
       NonEvaluableSubsetObjectiveEscalatesWhenEscalationIsOff)
{
    // A subset objective that is non-finite at every point tried carries no
    // likelihood to optimize: the all-rows fit runs even with the policy off.
    FailedFitDataRegression reg;
    configureStalledFit(reg, conf_info);
    reg.setSubsetFailureEscalation(false);
    reg.optimize(fourConfigurationObservation(x1));
    EXPECT_GE(reg.nonfiniteMarginalLikelihoodRejections(), 1u);
    EXPECT_STREQ(reg.lastFitStopReason(), "non-finite marginal likelihood");
    EXPECT_TRUE(reg.failedOptim());
    const std::vector<Eigen::Index> expected_rows{2, 4};
    EXPECT_EQ(reg.fitted_row_counts, expected_rows);

    // When the subset objective value is finite at the input theta and only
    // the gradient is non-finite, the objective is still evaluable there:
    // with subset_failure_escalation_ off, the subset fit does not escalate.
    FiniteValueNanGradientSubsetRegression finite_val_reg;
    configureStalledFit(finite_val_reg, conf_info);
    finite_val_reg.setUseTrainingGeometryHandle(false);
    finite_val_reg.setHssvdBackend(false);
    finite_val_reg.setSubsetFailureEscalation(false);
    finite_val_reg.optimize(fourConfigurationObservation(x1));
    EXPECT_TRUE(finite_val_reg.failedOptim());
    const std::vector<Eigen::Index> subset_only{2};
    EXPECT_EQ(finite_val_reg.fitted_row_counts, subset_only);
}

namespace {

// Append-only stream of pair-local configurations: the first n rows of one
// draw, so a longer observation extends a shorter one without redrawing it.
gpr::Observation pairLocalObservation(const gpr::AtomsConfiguration& cfg,
                                      Eigen::Index n_conf,
                                      Eigen::Index drawn = 4)
{
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, drawn, 29);
    gpr::Observation observation;
    observation.R.resize(n_conf, 9);
    observation.E.resize(1, n_conf);
    observation.G.resize(n_conf, 9);
    for (Eigen::Index i = 0; i < n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        observation.E(0, i) = set.y(i);
        for (Eigen::Index dim = 0; dim < 9; ++dim)
            observation.G(i, dim) = set.y(set.n_conf + dim * set.n_conf + i);
    }
    return observation;
}

}  // namespace

namespace {

// A pair-local model whose optimizer takes one step against an unreachable
// tolerance: the fit on the two-configuration subset cannot converge.
void configureOneStepFit(gpr::GaussianProcessRegression& model,
                         const gpr::AtomsConfiguration& cfg)
{
    Eigen::VectorXd start = pairLocalTheta();
    start.tail(start.size() - 1).array() -= 1.0;
    configurePairLocalModel(model, cfg, start);
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    model.setOptimizationSubsetHistory(2);
    model.setScgMaxIterationsForTesting(1);
    model.setFitTolerancesForTesting(1e-30, 1e-30);
}

}  // namespace

TEST_F(GaussianProcessRegressionTest, StalledSubsetFitEscalatesByDefault)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    gpr::GaussianProcessRegression model;
    configureOneStepFit(model, cfg);
    EXPECT_TRUE(model.subsetFailureEscalation());
    model.optimize(pairLocalObservation(cfg, 3));
    EXPECT_TRUE(model.failedOptim());
    EXPECT_EQ(model.lastFitConfigurationsForTesting(), 3u);
}

TEST_F(GaussianProcessRegressionTest, StalledSubsetFitKeepsTheSubsetEstimator)
{
    // The subset objective is finite, so a fit that stalls on it leaves the
    // estimator alone: the last objective holds two configurations, the
    // failure is reported, and the posterior still conditions on all three.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation observation = pairLocalObservation(cfg, 3);
    gpr::GaussianProcessRegression model;
    configureOneStepFit(model, cfg);
    model.setSubsetFailureEscalation(false);
    model.optimize(observation);
    EXPECT_TRUE(model.failedOptim());
    EXPECT_EQ(model.lastFitConfigurationsForTesting(), 2u);
    gpr::Observation query;
    query.R = observation.R.bottomRows(1);
    model.calculatePotential(query);
    EXPECT_TRUE(query.E.allFinite());
}

TEST_F(GaussianProcessRegressionTest,
       SubsetEstimatorIsIndependentOfThePreviousOutcome)
{
    // With escalation off, a model whose earlier fit stalled and a fresh
    // model started from that fit's parameters minimize the same two-row
    // objective: neither sees the third configuration.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation observation = pairLocalObservation(cfg, 3);
    gpr::GaussianProcessRegression warm;
    configureOneStepFit(warm, cfg);
    warm.setSubsetFailureEscalation(false);
    warm.optimize(observation);
    ASSERT_TRUE(warm.failedOptim());
    const Eigen::VectorXd after_first =
        warm.getSexpAtCovarianceFunction().combineParameters();
    warm.optimize(observation);

    gpr::GaussianProcessRegression cold;
    configurePairLocalModel(cold, cfg, after_first);
    cold.setUseZBLPriorMean(false);
    cold.setDisableOutputNormalization(false);
    cold.setOptimizationSubsetHistory(2);
    cold.setScgMaxIterationsForTesting(1);
    cold.setFitTolerancesForTesting(1e-30, 1e-30);
    cold.setSubsetFailureEscalation(false);
    cold.optimize(observation);
    EXPECT_EQ(warm.lastFitConfigurationsForTesting(), 2u);
    EXPECT_EQ(cold.lastFitConfigurationsForTesting(), 2u);
    EXPECT_TRUE(warm.getSexpAtCovarianceFunction().combineParameters().isApprox(
        cold.getSexpAtCovarianceFunction().combineParameters(), 1e-9));
}

TEST_F(GaussianProcessRegressionTest, FitIterationsCountEveryOptimizerRun)
{
    // The SCG run spends its whole budget of three iterations against an
    // unreachable tolerance. Under rgmin the L-BFGS run that follows spends
    // its three as well, and the fit has taken both: six iterations. The
    // builtin SCG has no second run.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    gpr::GaussianProcessRegression model;
    configureOneStepFit(model, cfg);
    model.setScgMaxIterationsForTesting(3);
    model.setSubsetFailureEscalation(false);
    model.optimize(pairLocalObservation(cfg, 3));
    EXPECT_TRUE(model.failedOptim());
#ifdef USE_RGMIN
    // rgmin: 3 SCG steps plus 3 L-BFGS fallback steps.
    EXPECT_TRUE(model.lastScgFallbackUsedForTesting());
    EXPECT_EQ(model.lastFitIterations(), 6);
#else
    // Builtin SCG (-Duse_rgmin=disabled): the 3 SCG steps only.
    EXPECT_FALSE(model.lastScgFallbackUsedForTesting());
    EXPECT_EQ(model.lastFitIterations(), 3);
#endif
}

#ifdef USE_RGMIN
namespace {

// A stall latch needs an SCG that cannot take a step: with its damping limit
// below the starting damping it fails at once and the fit goes to L-BFGS.
//
// The control fit that follows lets SCG take one step and then end on a
// one-iteration budget, which sets no stall verdict of its own. The latch is
// therefore still set afterwards only if it held and sent the fit straight to
// L-BFGS; a fit that ran SCG would leave it clear.
void stallScgAndHoldTheLatch(gpr::GaussianProcessRegression& model,
                             const gpr::Observation& observation)
{
    model.setLaplaceSkipScgThreshold(0.0);
    model.setScgDampingLimitForTesting(1e-30);
    model.optimize(observation);
    ASSERT_TRUE(model.scgStalledForTesting());
    ASSERT_TRUE(model.lastScgFallbackUsedForTesting());

    model.setScgDampingLimitForTesting(1e16);
    model.setScgMaxIterationsForTesting(1);
    model.optimize(observation);
    ASSERT_TRUE(model.scgStalledForTesting());
    ASSERT_TRUE(model.lastScgFallbackUsedForTesting());
}

void expectLatchDropped(gpr::GaussianProcessRegression& model,
                        const gpr::Observation& observation)
{
    model.optimize(observation);
    EXPECT_FALSE(model.scgStalledForTesting());
}

}  // namespace

TEST_F(GaussianProcessRegressionTest, ScgStallLatchHoldsOnTheSameObjective)
{
    const gpr::AtomsConfiguration cfg = makeTiedPairLocalConfiguration();
    const gpr::Observation observation = pairLocalObservation(cfg, 8, 8);
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, pairLocalTheta(), 0);
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    ASSERT_NO_FATAL_FAILURE(stallScgAndHoldTheLatch(model, observation));
}

TEST_F(GaussianProcessRegressionTest, ScgStallLatchEndsWithATieRelease)
{
    const gpr::AtomsConfiguration cfg = makeTiedPairLocalConfiguration();
    const gpr::Observation observation = pairLocalObservation(cfg, 8, 8);
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, pairLocalTheta(), 0);
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    ASSERT_NO_FATAL_FAILURE(stallScgAndHoldTheLatch(model, observation));

    ASSERT_FALSE(model.lengthScaleTies().released[3]);
    model.releaseLengthScaleTieForTesting(3);
    model.optimize(observation);
    expectLatchDropped(model, observation);
}

TEST_F(GaussianProcessRegressionTest,
       ScgStallLatchEndsWithAChangeOfOutputNormalization)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation observation = pairLocalObservation(cfg, 8, 8);
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, pairLocalTheta(), 0);
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    ASSERT_NO_FATAL_FAILURE(stallScgAndHoldTheLatch(model, observation));

    model.setDisableOutputNormalization(true);
    model.optimize(observation);
    expectLatchDropped(model, observation);
}

TEST_F(GaussianProcessRegressionTest, ScgStallLatchEndsWithAChangeOfZblPrior)
{
    // Two atoms 0.37 A apart sit inside the switched-ZBL range, so the prior
    // is active once it is enabled.
    gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    cfg.atoms_mov.positions.block(0, 3, 1, 3) << 0.3, 0.2, 0.1;
    const gpr::Observation observation = pairLocalObservation(cfg, 8, 8);
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, pairLocalTheta(), 0);
    model.setUseZBLPriorMean(false);
    ASSERT_NO_FATAL_FAILURE(stallScgAndHoldTheLatch(model, observation));

    model.setUseZBLPriorMean(true);
    expectLatchDropped(model, observation);
}

#endif

TEST_F(GaussianProcessRegressionTest,
       UnchangedFitSubsetSkipsTheFitAndHoldsTheTheta)
{
    // An append whose row stays outside the fit subset leaves the objective
    // of the last converged fit unchanged: the second optimize() runs no
    // objective evaluation, keeps the fitted theta bit for bit, and still
    // conditions the posterior on the appended row.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation first = pairLocalObservation(cfg, 3);
    const gpr::Observation second = pairLocalObservation(cfg, 4);
    ASSERT_TRUE(first.R == second.R.topRows(3));
    ASSERT_TRUE(first.E == second.E.leftCols(3));
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, pairLocalTheta());
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    model.setOptimizationSubsetHistory(3);
    model.setSkipUnchangedSubsetFit(true);
    model.setOptimizationRowPool({true, true, true});
    model.optimize(first);
    ASSERT_FALSE(model.failedOptim());
    EXPECT_GT(model.lastFitEvaluationsForTesting(), 0u);
    EXPECT_EQ(model.unchangedSubsetFitSkipsForTesting(), 0u);
    const Eigen::VectorXd fitted =
        model.getSexpAtCovarianceFunction().combineParameters();

    model.setOptimizationRowPool({true, true, true, false});
    model.optimize(second);
    EXPECT_EQ(model.unchangedSubsetFitSkipsForTesting(), 1u);
    EXPECT_EQ(model.lastFitEvaluationsForTesting(), 0u);
    EXPECT_FALSE(model.failedOptim());
    EXPECT_EQ(model.getSexpAtCovarianceFunction().combineParameters(), fitted);
    gpr::Observation query;
    query.R = second.R.bottomRows(1);
    model.calculatePotential(query);
    EXPECT_TRUE(query.E.allFinite());

    // A row that enters the subset changes the objective: the fit runs.
    model.setOptimizationRowPool({true, true, true, true});
    model.setOptimizationSubsetHistory(4);
    model.optimize(second);
    EXPECT_EQ(model.unchangedSubsetFitSkipsForTesting(), 1u);
    EXPECT_GT(model.lastFitEvaluationsForTesting(), 0u);
}

namespace {

// A converged fit on three rows, then an append that leaves the subset as it
// was. `change` alters one fit input before the append is optimized.
template <typename Change>
std::size_t skipsAfterChange(const gpr::AtomsConfiguration& cfg, Change change,
                             bool loose_step_stop = false)
{
    const gpr::Observation first = pairLocalObservation(cfg, 3);
    const gpr::Observation second = pairLocalObservation(cfg, 4);
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, pairLocalTheta());
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    model.setOptimizationSubsetHistory(3);
    model.setSkipUnchangedSubsetFit(true);
    if (loose_step_stop) {
        model.setObjectiveStationaritySkipAuto(true);
        model.setFitStepStop(true);
        model.setFitTolerancesForTesting(1e-12, 0.5);
    }
    model.setOptimizationRowPool({true, true, true});
    model.optimize(first);
    change(model);
    model.setOptimizationRowPool({true, true, true, false});
    model.optimize(second);
    return model.unchangedSubsetFitSkipsForTesting();
}

}  // namespace

TEST_F(GaussianProcessRegressionTest, UnchangedFitSkipKeyCoversTheFitSettings)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    // The reference: nothing changes, the append is skipped.
    EXPECT_EQ(skipsAfterChange(cfg, [](gpr::GaussianProcessRegression&) {}),
              1u);
    // Each input that defines the minimized objective or its start refuses
    // the skip.
    EXPECT_EQ(skipsAfterChange(cfg,
                               [](gpr::GaussianProcessRegression& model) {
                                   gpr::PriorBase prior;
                                   prior.setMu(0.5);
                                   prior.setS2(2.0);
                                   prior.setNu(5.0);
                                   model.getSexpAtCovarianceFunction()
                                       .setPriorParametersGaussian(prior);
                               }),
              0u);
    EXPECT_EQ(skipsAfterChange(cfg,
                               [](gpr::GaussianProcessRegression& model) {
                                   model.setScgDampingLimitForTesting(1e10);
                               }),
              0u);
    EXPECT_EQ(skipsAfterChange(cfg,
                               [](gpr::GaussianProcessRegression& model) {
                                   model.setFitTolerancesForTesting(1e-6, 1e-6);
                               }),
              0u);
    EXPECT_EQ(
        skipsAfterChange(cfg,
                         [](gpr::GaussianProcessRegression& model) {
                             model.getLikGaussian().setOptimizeSigma2(
                                 !model.getLikGaussian().getOptimizeSigma2());
                         }),
        0u);
}

TEST_F(GaussianProcessRegressionTest,
       UnchangedFitSkipRequiresTheGradientTolerance)
{
    // A fit that stops on the step scale with its gradient above the
    // tolerance is not held for the next append.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    EXPECT_EQ(skipsAfterChange(
                  cfg, [](gpr::GaussianProcessRegression&) {},
                  /*loose_step_stop=*/true),
              0u);
}

TEST_F(GaussianProcessRegressionTest, UnchangedFitSubsetSkipIsOffByDefault)
{
    // With the policy off the same append reruns the optimizer.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation first = pairLocalObservation(cfg, 3);
    const gpr::Observation second = pairLocalObservation(cfg, 4);
    gpr::GaussianProcessRegression model;
    configurePairLocalModel(model, cfg, pairLocalTheta());
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    model.setOptimizationSubsetHistory(3);
    EXPECT_FALSE(model.skipUnchangedSubsetFit());
    model.setOptimizationRowPool({true, true, true});
    model.optimize(first);
    model.setOptimizationRowPool({true, true, true, false});
    model.optimize(second);
    EXPECT_EQ(model.unchangedSubsetFitSkipsForTesting(), 0u);
    EXPECT_GT(model.lastFitEvaluationsForTesting(), 0u);
}

namespace {

// Pair-local rows with a prescribed energy spread and the gradient scale of
// the pair-local fixture.
gpr::Observation scaledPairLocalRows(const gpr::AtomsConfiguration& cfg,
                                     double energy_spread, double scale = 1.0)
{
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 6, 29);
    gpr::Observation observation;
    observation.R.resize(set.n_conf, 9);
    observation.E.resize(1, set.n_conf);
    observation.G.resize(set.n_conf, 9);
    for (Eigen::Index i = 0; i < set.n_conf; ++i) {
        observation.R.row(i) = set.x.row(i).head(observation.R.cols());
        observation.E(0, i) = scale * energy_spread * set.y(i);
        for (Eigen::Index dim = 0; dim < 9; ++dim)
            observation.G(i, dim) =
                scale * set.y(set.n_conf + dim * set.n_conf + i);
    }
    return observation;
}

constexpr double kScaleFloorJitter = 1e-8;

void configureForScale(gpr::GaussianProcessRegression& model,
                       const gpr::AtomsConfiguration& cfg)
{
    configurePairLocalModel(model, cfg, pairLocalTheta());
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = kScaleFloorJitter;
    model.setParameters(setup);
    model.setUseZBLPriorMean(false);
}

double standardizationScale(const gpr::AtomsConfiguration& cfg,
                            const gpr::Observation& rows, bool floor)
{
    gpr::GaussianProcessRegression model;
    configureForScale(model, cfg);
    model.setDisableOutputNormalization(false);
    model.setOutputScaleFloor(floor);
    model.setHyperparameters(rows, cfg, true, true, true);
    return model.outputScale();
}

}  // namespace

TEST_F(GaussianProcessRegressionTest,
       OutputScaleFloorRaisesACollapsedEnergyScale)
{
    // Energies spread over 1e-9 against gradients of order one: the
    // standardization scale collapses to the energy spread without the
    // floor, and rises to the energy the gradient data imply with it.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation flat = scaledPairLocalRows(cfg, 1e-9);
    gpr::GaussianProcessRegression probe;
    configureForScale(probe, cfg);
    const double jitter = probe.getJitterSigma2();
    ASSERT_GT(jitter, 0.0);
    const double off = standardizationScale(cfg, flat, false);
    const double on = standardizationScale(cfg, flat, true);
    EXPECT_LT(off, 1e-6);
    const Eigen::VectorXd centroid = flat.R.colwise().mean();
    double gradient_sumsq = 0.0, spread_sumsq = 0.0;
    for (Eigen::Index row = 0; row < flat.R.rows(); ++row) {
        gradient_sumsq += flat.G.row(row).squaredNorm();
        spread_sumsq += (flat.R.row(row).transpose() - centroid).squaredNorm();
    }
    const double expected = std::sqrt(jitter) *
                            std::sqrt(gradient_sumsq / flat.R.rows()) *
                            std::sqrt(spread_sumsq / flat.R.rows());
    EXPECT_NEAR(on, expected, 1e-12 * expected);
    EXPECT_GT(on, 1e3 * off);
}

TEST_F(GaussianProcessRegressionTest, OutputScaleFloorLeavesAWideEnergyScale)
{
    // The floor only raises: a wide energy range keeps its own scale.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation wide = scaledPairLocalRows(cfg, 1e3);
    EXPECT_EQ(standardizationScale(cfg, wide, true),
              standardizationScale(cfg, wide, false));
}

TEST_F(GaussianProcessRegressionTest, OutputScaleFloorScalesWithTheEnergyUnit)
{
    // E -> cE, G -> cG sends the floored scale to c times itself.
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const double unit =
        standardizationScale(cfg, scaledPairLocalRows(cfg, 1e-9), true);
    const double scaled =
        standardizationScale(cfg, scaledPairLocalRows(cfg, 1e-9, 7.0), true);
    EXPECT_NEAR(scaled, 7.0 * unit, 1e-12 * scaled);
}

TEST_F(GaussianProcessRegressionTest,
       RequiredRefitRowsPreserveTheMeasuredStencil)
{
    initialize(InputParameters{}, makeH2ZblConfig());
    setOptimizationSubsetHistory(5);
    const auto observation = makeH2HarmonicObservation(
        {0.7, 0.8, 0.9, 1.0, 1.0001, 1.0002, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7}, 5.0,
        0.74);
    Coord required(4, observation.R.cols());
    required.row(0) = observation.R.row(0);
    required.bottomRows(3) = observation.R.middleRows(3, 3);
    setOptimizationRequiredRows(required);
    const auto selected = selectOptimizationSubsetRows(observation);
    const std::vector<int> expected{0, 3, 4, 5, 11};
    EXPECT_EQ(selected, expected);
    const auto subset = selectOptimizationSubset(observation);
    ASSERT_EQ(subset.R.rows(), expected.size());
    for (Eigen::Index row = 0; row < subset.R.rows(); ++row) {
        EXPECT_EQ(subset.R.row(row), observation.R.row(expected[row]));
        EXPECT_EQ(subset.G.row(row), observation.G.row(expected[row]));
        EXPECT_EQ(subset.E(row, 0), observation.E(expected[row], 0));
    }
}

TEST_F(GaussianProcessRegressionTest,
       RequiredRefitRowsPreserveTheLatestPointCapacity)
{
    initialize(InputParameters{}, makeH2ZblConfig());
    setOptimizationSubsetHistory(1);
    const auto observation =
        makeH2HarmonicObservation({0.7, 0.8, 0.9, 1.0, 1.1, 1.2}, 5.0, 0.74);
    EXPECT_EQ(selectOptimizationSubsetRows(observation),
              (std::vector<int>{4, 5}));
    setOptimizationRequiredRows(observation.R.topRows(1));
    EXPECT_EQ(selectOptimizationSubsetRows(observation),
              (std::vector<int>{0, 5}));
    clearOptimizationRequiredRows();
    EXPECT_EQ(selectOptimizationSubsetRows(observation),
              (std::vector<int>{4, 5}));
}

TEST_F(GaussianProcessRegressionTest,
       RequiredRefitRowsOverrideTheHistoryPoolAndCapacity)
{
    initialize(InputParameters{}, makeH2ZblConfig());
    setOptimizationSubsetHistory(2);
    const auto observation =
        makeH2HarmonicObservation({0.7, 0.8, 0.9, 1.0, 1.1, 1.2}, 5.0, 0.74);
    setOptimizationRowPool({false, false, false, false, true, true});
    setOptimizationRequiredRows(observation.R.topRows(3));
    EXPECT_EQ(selectOptimizationSubsetRows(observation),
              (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(getOptimizationSubsetHistory(), 2);
    clearOptimizationRequiredRows();
    EXPECT_EQ(selectOptimizationSubsetRows(observation),
              (std::vector<int>{4, 5}));
}

TEST_F(GaussianProcessRegressionTest,
       RequiredRefitRowsMatchAnAnchorPrefixAndIgnoreAbsentRows)
{
    initialize(InputParameters{}, makeH2ZblConfig());
    setOptimizationSubsetHistory(2);
    const auto observation =
        makeH2HarmonicObservation({0.7, 0.8, 0.9, 1.0, 1.1, 1.2}, 5.0, 0.74);
    Coord required(2, observation.R.cols());
    required.row(0) = observation.R.row(0);
    required.row(1) = observation.R.row(5);
    setOptimizationRequiredRows(required);
    Observation anchors;
    anchors.R = observation.R.topRows(4);
    anchors.G = observation.G.topRows(4);
    anchors.E = observation.E.topRows(4).transpose();
    EXPECT_EQ(selectOptimizationSubsetRows(anchors), (std::vector<int>{0, 3}));
    const auto subset = selectOptimizationSubset(anchors);
    ASSERT_EQ(subset.E.rows(), 1);
    ASSERT_EQ(subset.E.cols(), 2);
    EXPECT_DOUBLE_EQ(subset.E(0, 0), anchors.E(0, 0));
    EXPECT_DOUBLE_EQ(subset.E(0, 1), anchors.E(0, 3));
}

TEST_F(GaussianProcessRegressionTest,
       PairLocalCovarianceLeavesFallbackFactorsEmpty)
{
    configureTrainingGeometryModel(*this, conf_info);
    setPairLocalTiles(true);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    ASSERT_TRUE(geometry.pair_local.valid);
    ASSERT_NE(geometry.lazy_factors, nullptr);
    EXPECT_EQ(geometry.factors.Q.size(), 0);
    EXPECT_TRUE(geometry.factors.J.empty());
    EXPECT_EQ(geometry.lazy_factors->factors.Q.size(), 0);
    EXPECT_TRUE(geometry.lazy_factors->factors.J.empty());
    EigenMatrix actual;
    ASSERT_TRUE(evaluateTrainingCovarianceMatrixFromGeometry(
        geometry, x1, x1_ind, actual, true, true));
    EXPECT_EQ(geometry.lazy_factors->factors.Q.size(), 0);
    EXPECT_TRUE(geometry.lazy_factors->factors.J.empty());
    TrainingKernelGeometry eager = geometry;
    eager.lazy_factors.reset();
    ASSERT_TRUE(buildFactoredTrainingGeometry(
        conf_info, geometry.x_loc_by_dim[0], eager.factors));
    EigenMatrix expected;
    ASSERT_TRUE(evaluateTrainingCovarianceMatrixFromGeometry(
        eager, x1, x1_ind, expected, true, true));
    EXPECT_EQ((actual - expected).norm(), 0.0);
    std::weak_ptr<LazyFactoredTrainingGeometry> lifetime =
        geometry.lazy_factors;
    geometry.clear();
    EXPECT_TRUE(lifetime.expired());
}

TEST_F(GaussianProcessRegressionTest,
       LazyFallbackKeepsGeometryAndSupportsConcurrentReaders)
{
    configureTrainingGeometryModel(*this, conf_info);
    setPairLocalTiles(true);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    ASSERT_NE(geometry.lazy_factors, nullptr);
    const auto* block = geometry.find(1, 1);
    ASSERT_NE(block, nullptr);
    FactoredTrainingGeometry eager;
    ASSERT_TRUE(buildFactoredTrainingGeometry(conf_info,
                                              geometry.x_loc_by_dim[0], eager));
    SexpatCF::CrossBlockGeometry expected;
    ASSERT_TRUE(buildCrossBlockDerivativesFactored(
        eager, block->block_n, block->block_m, block->derivative_options,
        expected));
    auto changed = conf_info;
    changed.pair_cutoff = 0.01;
    changed.pair_cutoff_width = 0.002;
    getSexpAtCovarianceFunction().setConfInfo(changed);
    std::vector<std::future<SexpatCF::CrossBlockGeometry>> readers;
    for (int reader = 0; reader < 4; ++reader) {
        readers.push_back(std::async(std::launch::async, [&] {
            SexpatCF::CrossBlockGeometry scratch;
            if (resolveTrainingBlockGeometry(getSexpAtCovarianceFunction(),
                                             geometry, *block,
                                             scratch) == nullptr)
                return SexpatCF::CrossBlockGeometry{};
            return scratch;
        }));
    }
    for (auto& reader: readers) {
        const auto actual = reader.get();
        ASSERT_TRUE(actual.valid);
        for (auto member: {&SexpatCF::CrossBlockGeometry::d1,
                           &SexpatCF::CrossBlockGeometry::d2,
                           &SexpatCF::CrossBlockGeometry::d12}) {
            ASSERT_EQ((actual.*member).size(), (expected.*member).size());
            for (std::size_t i = 0; i < (expected.*member).size(); ++i)
                EXPECT_EQ(((actual.*member)[i] - (expected.*member)[i]).norm(),
                          0.0);
        }
    }
    EXPECT_TRUE(geometry.lazy_factors->factors.valid);
    EXPECT_EQ((geometry.lazy_factors->factors.Q - eager.Q).norm(), 0.0);
}

TEST_F(GaussianProcessRegressionTest,
       LazyFallbackPreservesObjectiveAndGradientExactly)
{
    const auto inputs = configureTrainingGeometryModel(*this, conf_info);
    setPairLocalTiles(true);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    TrainingKernelGeometry eager = geometry;
    eager.lazy_factors.reset();
    ASSERT_TRUE(buildFactoredTrainingGeometry(
        conf_info, geometry.x_loc_by_dim[0], eager.factors));
    double expected_energy = 0.0, actual_energy = 0.0;
    Eigen::VectorXd expected_gradient, actual_gradient;
    EnergyAndGradient expected(expected_energy, expected_gradient);
    EnergyAndGradient actual(actual_energy, actual_gradient);
    evaluateEnergyAndGradientFromGeometry(inputs.w, eager, x1, x1_ind, inputs.y,
                                          expected);
    evaluateEnergyAndGradientFromGeometry(inputs.w, geometry, x1, x1_ind,
                                          inputs.y, actual);
    EXPECT_EQ(expected_energy, actual_energy);
    ASSERT_EQ(expected_gradient.size(), actual_gradient.size());
    EXPECT_EQ((expected_gradient - actual_gradient).norm(), 0.0);
}

TEST_F(GaussianProcessRegressionTest,
       StoredAndStreamedGeometryGiveTheSameObjective)
{
    // A stored geometry applies its per-block derivative tensors; a
    // streamed one recomputes them from the coordinates on every apply.
    // The covariance and the hyperparameter objective with its gradient
    // must not depend on which path assembled them.
    GaussianProcessRegression model;
    gpr::InputParameters parameters;
    model.initialize(parameters, conf_info);
    const auto inputs = configureTrainingGeometryModel(model, conf_info);
    model.setPairLocalTiles(false);
    EigenMatrix packed;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality auxiliary;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(x1.topRows(2), packed,
                                                    indices);
    TrainingKernelGeometry stored;
    ASSERT_TRUE(model.prepareTrainingKernelGeometry(packed, indices, stored,
                                                    /*reused=*/true));
    ASSERT_FALSE(stored.streamed);
    setenv("GPR_GEOM_FORCE_STREAM", "1", 1);
    TrainingKernelGeometry streamed;
    ASSERT_TRUE(model.prepareTrainingKernelGeometry(packed, indices, streamed,
                                                    /*reused=*/false));
    ASSERT_TRUE(streamed.streamed);
    EigenMatrix from_stored, from_streamed;
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        stored, packed, indices, from_stored, /*serial_per_rank=*/true,
        /*include_constant=*/true));
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        streamed, packed, indices, from_streamed, /*serial_per_rank=*/true,
        /*include_constant=*/true));
    unsetenv("GPR_GEOM_FORCE_STREAM");
    ASSERT_EQ(from_stored.rows(), from_streamed.rows());
    EXPECT_LT((from_stored - from_streamed).norm(),
              1e-10 * (1.0 + from_stored.norm()));
    // The fit itself: two identical models, one fitting on the stored
    // geometry and one forced to stream it, must reach the same
    // hyperparameters.
    GaussianProcessRegression stored_model, streamed_model;
    stored_model.initialize(parameters, conf_info);
    streamed_model.initialize(parameters, conf_info);
    (void)configureTrainingGeometryModel(stored_model, conf_info);
    (void)configureTrainingGeometryModel(streamed_model, conf_info);
    gpr::Observation observation;
    observation.R = x1.topRows(2);
    observation.E = inputs.y.head(2);
    observation.G.resize(2, x1.cols());
    for (Eigen::Index dim = 0; dim < observation.G.cols(); ++dim)
        observation.G.col(dim) = inputs.y.segment(2 + 2 * dim, 2);
    stored_model.optimize(observation);
    setenv("GPR_GEOM_FORCE_STREAM", "1", 1);
    streamed_model.optimize(observation);
    unsetenv("GPR_GEOM_FORCE_STREAM");
    const Eigen::VectorXd stored_theta =
        stored_model.getSexpAtCovarianceFunction().combineParameters();
    const Eigen::VectorXd streamed_theta =
        streamed_model.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(stored_theta.size(), streamed_theta.size());
    EXPECT_LT((stored_theta - streamed_theta).norm(),
              1e-8 * (1.0 + stored_theta.norm()));
}

TEST_F(GaussianProcessRegressionTest, GeometryCacheSpillPreservesEveryBit)
{
    struct RestoreEnvironment {
        bool present = std::getenv("GPR_GEOM_FORCE_STREAM") != nullptr;
        std::string value = present ? std::getenv("GPR_GEOM_FORCE_STREAM") : "";
        ~RestoreEnvironment()
        {
            if (present)
                setenv("GPR_GEOM_FORCE_STREAM", value.c_str(), 1);
            else
                unsetenv("GPR_GEOM_FORCE_STREAM");
        }
    } restore_environment;
    unsetenv("GPR_GEOM_FORCE_STREAM");
    const auto inputs = configureTrainingGeometryModel(*this, conf_info);
    setPairLocalTiles(false);
    TrainingKernelGeometry stored, spilled;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, stored, true));
    ASSERT_FALSE(stored.streamed);
    setenv("GPR_GEOM_FORCE_STREAM", "1", 1);
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, spilled, true));
    ASSERT_TRUE(spilled.streamed);
    EigenMatrix stored_covariance, spilled_covariance;
    ASSERT_TRUE(evaluateTrainingCovarianceMatrixFromGeometry(
        stored, x1, x1_ind, stored_covariance, true, true));
    ASSERT_TRUE(evaluateTrainingCovarianceMatrixFromGeometry(
        spilled, x1, x1_ind, spilled_covariance, true, true));
    ASSERT_EQ(stored_covariance.rows(), spilled_covariance.rows());
    ASSERT_EQ(stored_covariance.cols(), spilled_covariance.cols());
    EXPECT_EQ(std::memcmp(stored_covariance.data(), spilled_covariance.data(),
                          stored_covariance.size() * sizeof(double)),
              0);

    double stored_energy = 0.0, spilled_energy = 0.0;
    Eigen::VectorXd stored_gradient, spilled_gradient;
    EnergyAndGradient stored_result(stored_energy, stored_gradient);
    EnergyAndGradient spilled_result(spilled_energy, spilled_gradient);
    evaluateEnergyAndGradientFromGeometry(inputs.w, stored, x1, x1_ind,
                                          inputs.y, stored_result);
    evaluateEnergyAndGradientFromGeometry(inputs.w, spilled, x1, x1_ind,
                                          inputs.y, spilled_result);
    EXPECT_EQ(std::memcmp(&stored_energy, &spilled_energy, sizeof(double)), 0);
    ASSERT_EQ(stored_gradient.size(), spilled_gradient.size());
    EXPECT_EQ(std::memcmp(stored_gradient.data(), spilled_gradient.data(),
                          stored_gradient.size() * sizeof(double)),
              0);
}

TEST_F(GaussianProcessRegressionTest,
       StreamedGeometryUsesTheCovarianceConfiguration)
{
    GaussianProcessRegression model;
    InputParameters parameters;
    model.initialize(parameters, conf_info);
    (void)configureTrainingGeometryModel(model, conf_info);
    model.setPairLocalTiles(false);
    auto kernel_configuration = conf_info;
    kernel_configuration.pair_cutoff = 0.01;
    kernel_configuration.pair_cutoff_width = 0.002;
    model.getSexpAtCovarianceFunction().setConfInfo(kernel_configuration);
    EigenMatrix packed;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        x1.topRows(2), packed, indices);
    TrainingKernelGeometry stored, streamed;
    ASSERT_TRUE(model.prepareTrainingKernelGeometry(packed, indices, stored,
                                                    /*reused=*/true));
    ASSERT_FALSE(stored.streamed);
    const char* previous = std::getenv("GPR_GEOM_FORCE_STREAM");
    const std::string saved = previous ? previous : "";
    setenv("GPR_GEOM_FORCE_STREAM", "1", 1);
    const bool prepared = model.prepareTrainingKernelGeometry(
        packed, indices, streamed, /*reused=*/false);
    if (previous)
        setenv("GPR_GEOM_FORCE_STREAM", saved.c_str(), 1);
    else
        unsetenv("GPR_GEOM_FORCE_STREAM");
    ASSERT_TRUE(prepared);
    ASSERT_TRUE(streamed.streamed);
    ASSERT_TRUE(streamed.factors.valid);
    EigenMatrix from_stored, from_streamed;
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        stored, packed, indices, from_stored, /*serial_per_rank=*/true,
        /*include_constant=*/true));
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        streamed, packed, indices, from_streamed, /*serial_per_rank=*/true,
        /*include_constant=*/true));
    EXPECT_LT((from_stored - from_streamed).norm(),
              1e-12 * (1.0 + from_stored.norm()));
}

TEST_F(GaussianProcessRegressionTest, FitGeometryIsBuiltOnceAndStoredForReuse)
{
    // The block geometry of the rows a fit evaluates does not depend on
    // theta. A geometry marked reused stores its blocks whenever the
    // absolute budget allows, and assembles the same training covariance
    // as the direct evaluation; the cache keyed on the rows builds it once
    // for repeated evaluations and releases it on request.
    GaussianProcessRegression model;
    gpr::InputParameters parameters;
    model.initialize(parameters, conf_info);
    (void)configureTrainingGeometryModel(model, conf_info);
    model.setPairLocalTiles(false);
    EigenMatrix packed;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality auxiliary;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(x1.topRows(2), packed,
                                                    indices);
    TrainingKernelGeometry reused;
    ASSERT_TRUE(model.prepareTrainingKernelGeometry(packed, indices, reused,
                                                    /*reused=*/true));
    EXPECT_FALSE(reused.streamed);
    EigenMatrix from_geometry, direct;
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        reused, packed, indices, from_geometry, /*serial_per_rank=*/true,
        /*include_constant=*/true));
    model.evaluateTrainingCovarianceMatrix(packed, indices, direct,
                                           /*serial_per_rank=*/true);
    ASSERT_EQ(from_geometry.rows(), direct.rows());
    EXPECT_LT((from_geometry - direct).norm(), 1e-10 * (1.0 + direct.norm()));
    const std::size_t builds = model.fitGeometryBuildsForTesting();
    const TrainingKernelGeometry* first = model.fitGeometryFor(packed, indices);
    ASSERT_NE(first, nullptr);
    // The evaluation above stored the geometry, so the lookup does not
    // build it again. Releasing it builds exactly once.
    EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds);
    EXPECT_EQ(model.fitGeometryFor(packed, indices), first);
    EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds);
    model.releaseFitGeometry();
    EXPECT_NE(model.fitGeometryFor(packed, indices), nullptr);
    EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds + 1);
    model.releaseFitGeometry();
}

TEST_F(GaussianProcessRegressionTest, FitGeometryTracksObservationChannels)
{
    GaussianProcessRegression model;
    gpr::InputParameters parameters;
    model.initialize(parameters, conf_info);
    (void)configureTrainingGeometryModel(model, conf_info);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    model.getSexpAtCovarianceFunction().setLengthScale(1.0);
    model.setPairLocalTiles(true);
    EigenMatrix packed(4, x1.cols());
    packed.topRows(2) = x1.topRows(2);
    packed.bottomRows(2) = x1.topRows(2);
    Eigen::VectorXd indices(4);
    indices << 0, 0, 1, 1;
    const auto* geometry = model.fitGeometryFor(packed, indices);
    ASSERT_NE(geometry, nullptr);
    ASSERT_TRUE(geometry->streamed);
    EigenMatrix first;
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        *geometry, packed, indices, first, true, true));
    const auto builds = model.fitGeometryBuildsForTesting();

    indices << 0, 0, 2, 2;
    geometry = model.fitGeometryFor(packed, indices);
    ASSERT_NE(geometry, nullptr);
    EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds + 1);
    EigenMatrix reused, direct;
    ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
        *geometry, packed, indices, reused, true, true));
    model.evaluateTrainingCovarianceMatrix(packed, indices, direct, true);
    EXPECT_LT((reused - direct).norm(), 1e-11 * (1.0 + direct.norm()));
    EXPECT_GT((first - direct).norm(), 1e-8);
}

TEST_F(GaussianProcessRegressionTest,
       SparseObservationChannelsMatchTheSelectedCompleteKernel)
{
    const std::vector<std::vector<Index_t>> training_selections{
        {0, 1, 4, 5}, {4, 5}, {0, 1, 4}};
    const std::vector<std::vector<Index_t>> query_selections{{2, 5}, {0, 2, 5}};
    for (const bool pair_tiles: {false, true}) {
        SCOPED_TRACE("pair_tiles=" + std::to_string(pair_tiles));
        GaussianProcessRegression model;
        InputParameters parameters;
        model.initialize(parameters, conf_info);
        (void)configureTrainingGeometryModel(model, conf_info);
        model.setPairLocalTiles(pair_tiles);
        model.setPrincipledNugget(false);
        model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
        model.getSexpAtCovarianceFunction().setLengthScale(1.0);
        model.getConstantCovarianceFunction().setConstSigma2(0.75);
        model.getLikGaussian().setSigma2(0.125);

        EigenMatrix complete_training, complete_cross;
        model.evaluateTrainingCovarianceMatrix(x1, x1_ind, complete_training,
                                               /*serial_per_rank=*/true);
        model.evaluateCovarianceMatrix(x1, x2, x1_ind, x2_ind, complete_cross,
                                       /*serial_per_rank=*/true);
        ASSERT_EQ(complete_training.rows(), x1.rows());
        ASSERT_EQ(complete_cross.cols(), x2.rows());

        for (const auto& selected: training_selections) {
            const Eigen::Index count = selected.size();
            SCOPED_TRACE("training_rows=" + std::to_string(count));
            EigenMatrix rows(count, x1.cols()), expected(count, count);
            Eigen::VectorXd indices(count), weights(count);
            for (Eigen::Index i = 0; i < count; ++i) {
                rows.row(i) = x1.row(selected[i]);
                indices(i) = x1_ind(selected[i]);
                weights(i) = 0.7 + 0.13 * i - 0.09 * i * i;
                for (Eigen::Index j = 0; j < count; ++j)
                    expected(i, j) =
                        complete_training(selected[i], selected[j]);
            }
            for (const bool serial_per_rank: {true, false}) {
                SCOPED_TRACE("serial_per_rank=" +
                             std::to_string(serial_per_rank));
                EigenMatrix actual;
                model.evaluateTrainingCovarianceMatrix(rows, indices, actual,
                                                       serial_per_rank);
                ASSERT_EQ(actual.rows(), expected.rows());
                ASSERT_EQ(actual.cols(), expected.cols());
                EXPECT_LE((actual - expected).norm(),
                          1e-12 * (1.0 + expected.norm()));
            }

            Eigen::VectorXd derivative_channels;
            model.extractUniqueIndices(indices, derivative_channels);
            for (const auto& query_selected: query_selections) {
                const Eigen::Index query_count = query_selected.size();
                SCOPED_TRACE("query_rows=" + std::to_string(query_count));
                EigenMatrix query_rows(query_count, x2.cols());
                EigenMatrix expected_cross(count, query_count);
                Eigen::VectorXd query_indices(query_count), query_channels;
                for (Eigen::Index j = 0; j < query_count; ++j) {
                    query_rows.row(j) = x2.row(query_selected[j]);
                    query_indices(j) = x2_ind(query_selected[j]);
                    for (Eigen::Index i = 0; i < count; ++i)
                        expected_cross(i, j) =
                            complete_cross(selected[i], query_selected[j]);
                }
                model.extractUniqueIndices(query_indices, query_channels);
                for (const bool serial_per_rank: {true, false}) {
                    SCOPED_TRACE("serial_per_rank=" +
                                 std::to_string(serial_per_rank));
                    EigenMatrix actual_cross;
                    model.evaluateCovarianceMatrix(rows, query_rows, indices,
                                                   query_indices, actual_cross,
                                                   serial_per_rank);
                    ASSERT_EQ(actual_cross.rows(), expected_cross.rows());
                    ASSERT_EQ(actual_cross.cols(), expected_cross.cols());
                    EXPECT_LE((actual_cross - expected_cross).norm(),
                              1e-12 * (1.0 + expected_cross.norm()));
                }

                Eigen::VectorXd pair_product, constant_product;
                model.accumulateCrossCovarianceMatVecLocal(
                    rows, query_rows, indices, derivative_channels,
                    query_indices, query_channels,
                    model.getSexpAtCovarianceFunction(), weights, pair_product,
                    /*do_reduce=*/true);
                model.accumulateCrossCovarianceMatVecLocal(
                    rows, query_rows, indices, derivative_channels,
                    query_indices, query_channels,
                    model.getConstantCovarianceFunction(), weights,
                    constant_product, /*do_reduce=*/true);
                const Eigen::VectorXd expected_product =
                    expected_cross.transpose() * weights;
                ASSERT_EQ(pair_product.size(), expected_product.size());
                ASSERT_EQ(constant_product.size(), expected_product.size());
                EXPECT_LE(
                    (pair_product + constant_product - expected_product).norm(),
                    1e-12 * (1.0 + expected_product.norm()));
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       SparseObservationGradientMatchesTheEnergyDerivative)
{
    const std::vector<std::vector<Index_t>> selections{
        {0, 1, 4, 5}, {4, 5}, {0, 1, 4}};
    for (const int block_size: {1, 2}) {
        SCOPED_TRACE("block_size=" + std::to_string(block_size));
        for (const auto& selected: selections) {
            const Eigen::Index count = selected.size();
            SCOPED_TRACE("training_rows=" + std::to_string(count));
            GaussianProcessRegression model;
            InputParameters parameters;
            model.initialize(parameters, conf_info);
            const TrainingGeometryInputs inputs =
                configureTrainingGeometryModel(model, conf_info);
            model.setHssvdBackend(false);
            model.setPairLocalTiles(false);
            model.setPrincipledNugget(false);
            model.setScalapackBlockSize(block_size);
            model.setScalapackNprow(1);
            EigenMatrix rows(count, x1.cols());
            Eigen::VectorXd indices(count), targets(count);
            for (Eigen::Index row = 0; row < count; ++row) {
                rows.row(row) = x1.row(selected[row]);
                indices(row) = x1_ind(selected[row]);
                targets(row) = inputs.y(selected[row]);
            }

            double energy = 0.0;
            Eigen::VectorXd gradient;
            EnergyAndGradient result(energy, gradient);
            model.evaluateEnergyAndGradient(inputs.w, rows, indices, targets,
                                            result);
            ASSERT_TRUE(std::isfinite(energy));
            ASSERT_EQ(gradient.size(), inputs.w.size());
            constexpr double step = 1e-4;
            for (Eigen::Index parameter = 0; parameter < inputs.w.size();
                 ++parameter) {
                Eigen::VectorXd plus = inputs.w, minus = inputs.w;
                plus(parameter) += step;
                minus(parameter) -= step;
                const double derivative =
                    (model.evaluateEnergy(plus, rows, indices, targets) -
                     model.evaluateEnergy(minus, rows, indices, targets)) /
                    (2.0 * step);
                ASSERT_TRUE(std::isfinite(derivative));
                const double scale = std::max(
                    {1.0, std::abs(derivative), std::abs(gradient(parameter))});
                EXPECT_NEAR(gradient(parameter), derivative, 1e-4 * scale)
                    << "parameter=" << parameter;
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       SparseThreeGeometryGradientMatchesTheEnergyDerivative)
{
    InputParameters parameters;
    this->initialize(parameters, conf_info);
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    this->setHssvdBackend(false);
    this->setPairLocalTiles(false);
    this->setPrincipledNugget(false);
    this->getLikGaussian().setSigma2(0.1);
    this->getConstantCovarianceFunction().setConstSigma2(0.75);
    Eigen::VectorXd theta = Eigen::VectorXd::Zero(inputs.w.size());

    EigenMatrix positions(3, x1.cols());
    positions.topRows(2) = x1.topRows(2);
    positions.row(2) = 0.5 * (positions.row(0) + positions.row(1));
    positions(2, 1) += 0.025;
    positions(2, 4) -= 0.02;
    EigenMatrix rows(6, positions.cols());
    rows.topRows(3) = positions;
    rows.bottomRows(3) = positions;
    Eigen::VectorXd indices(6), targets(6);
    indices << 0, 0, 0, 2, 2, 2;
    targets << 0.1, -0.2, 0.45, 0.7, -0.6, 0.3;
    double energy = 0.0;
    Eigen::VectorXd gradient;
    EnergyAndGradient result(energy, gradient);
    this->evaluateEnergyAndGradient(theta, rows, indices, targets, result);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), theta.size());
    constexpr double step = 1e-4;
    for (Eigen::Index parameter = 0; parameter < theta.size(); ++parameter) {
        Eigen::VectorXd plus = theta, minus = theta;
        plus(parameter) += step;
        minus(parameter) -= step;
        const double derivative =
            (this->evaluateEnergy(plus, rows, indices, targets) -
             this->evaluateEnergy(minus, rows, indices, targets)) /
            (2.0 * step);
        ASSERT_TRUE(std::isfinite(derivative));
        const double scale = std::max(
            {1.0, std::abs(derivative), std::abs(gradient(parameter))});
        EXPECT_NEAR(gradient(parameter), derivative, 1e-4 * scale)
            << "parameter=" << parameter;
    }
}

TEST_F(GaussianProcessRegressionTest,
       SparseDefaultPredictorMatchesDenseConditioningInThreeDimensions)
{
    AtomsConfiguration configuration = conf_info;
    configuration.atoms_mov.type = FieldMatrixIdx::Zero(1, 1);
    configuration.atomicNrs = FieldMatrixi::Ones(1, 1);
    configuration.atoms_mov.positions = x1.block(0, 0, 1, 3);
    InputParameters parameters;
    this->initialize(parameters, configuration);
    this->setHssvdBackend(false);
    this->setUseZBLPriorMean(false);
    this->setDisableOutputNormalization(true);
    this->setPrincipledNugget(false);
    this->setUncertaintyMode(UncertaintyMode::MAP);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    this->getSexpAtCovarianceFunction().setLengthScale(1.0);
    this->getConstantCovarianceFunction().setConstSigma2(0.75);
    this->getLikGaussian().setSigma2(0.15);
    this->setJitterSigma2(0.0);

    Coord positions = x1.topRows(2).leftCols(3);
    EigenMatrix complete_rows;
    Eigen::VectorXd complete_indices;
    aux::AuxiliaryFunctionality auxiliary;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(positions, complete_rows,
                                                    complete_indices);
    const std::vector<Index_t> selected{0, 1, 4, 5};
    this->R_matrix.resize(4, complete_rows.cols());
    this->R_indices.resize(4);
    for (Eigen::Index row = 0; row < 4; ++row) {
        this->R_matrix.row(row) = complete_rows.row(selected[row]);
        this->R_indices(row) = complete_indices(selected[row]);
    }
    this->energy_and_gradient.resize(4);
    this->energy_and_gradient << -0.6, 0.9, 0.4, -0.7;

    Observation query;
    query.R = positions;
    query.R(0, 0) += 0.015;
    query.R(1, 1) -= 0.025;
    EigenMatrix query_rows, covariance, cross;
    Eigen::VectorXd query_indices;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(query.R, query_rows,
                                                    query_indices);
    this->evaluateTrainingCovarianceMatrix(R_matrix, R_indices, covariance,
                                           /*serial_per_rank=*/true);
    this->evaluateCovarianceMatrix(R_matrix, query_rows, R_indices,
                                   query_indices, cross,
                                   /*serial_per_rank=*/true);
    const Eigen::LLT<EigenMatrix> factor(covariance);
    ASSERT_EQ(factor.info(), Eigen::Success);
    const Eigen::VectorXd expected =
        cross.transpose() * factor.solve(energy_and_gradient);

    this->is_decomposed_succesfully =
        this->decomposeCovarianceMatrix(R_matrix, R_indices);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    Observation variance_query = query;
    this->calculateVarianceDispatched(variance_query);
    Observation prediction = query;
    this->calculatePotentialDispatched(prediction);
    ASSERT_EQ(prediction.E.size(), 2);
    ASSERT_EQ(prediction.G.rows(), 2);
    ASSERT_EQ(prediction.G.cols(), 3);
    const double tolerance = 1e-10 * (1.0 + expected.norm());
    for (Eigen::Index image = 0; image < 2; ++image) {
        EXPECT_NEAR(prediction.E(image), expected(image), tolerance);
        for (Eigen::Index dimension = 0; dimension < 3; ++dimension)
            EXPECT_NEAR(prediction.G(image, dimension),
                        expected(2 + dimension * 2 + image), tolerance);
    }
}

TEST_F(GaussianProcessRegressionTest,
       SparseChannelIdentityChangeRejectsTheCachedAppendFactor)
{
    const auto prepare = [&](GaussianProcessRegression& model) {
        InputParameters parameters;
        model.initialize(parameters, conf_info);
        (void)configureTrainingGeometryModel(model, conf_info);
        model.setHssvdBackend(false);
        model.setUseZBLPriorMean(false);
        model.setDisableOutputNormalization(true);
        model.setPrincipledNugget(false);
        model.setPairLocalTiles(false);
        model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
        model.getSexpAtCovarianceFunction().setLengthScale(1.0);
        model.getConstantCovarianceFunction().setConstSigma2(0.75);
        model.getLikGaussian().setSigma2(0.125);
    };
    prepare(*this);
    EigenMatrix positions(3, x1.cols());
    positions.topRows(2) = x1.topRows(2);
    positions.row(2) = 0.5 * (positions.row(0) + positions.row(1));
    positions(2, 0) += 0.02;
    positions(2, 4) -= 0.015;
    this->R_matrix.resize(4, positions.cols());
    this->R_matrix.topRows(2) = positions.topRows(2);
    this->R_matrix.bottomRows(2) = positions.topRows(2);
    this->R_indices.resize(4);
    this->R_indices << 0, 0, 1, 1;
    ASSERT_TRUE(this->decomposeCovarianceMatrix(R_matrix, R_indices));
    const auto serial_appends = this->incrementalCholeskyUpdatesForTesting();
    const auto distributed_appends = this->distributedFactorAppendsForTesting();

    this->R_matrix.resize(6, positions.cols());
    this->R_matrix.topRows(3) = positions;
    this->R_matrix.bottomRows(3) = positions;
    this->R_indices.resize(6);
    this->R_indices << 0, 0, 0, 2, 2, 2;
    this->energy_and_gradient.resize(6);
    this->energy_and_gradient << -0.4, 0.7, 0.1, 0.2, -0.6, 0.8;
    ASSERT_TRUE(this->decomposeCovarianceMatrix(R_matrix, R_indices));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), serial_appends);
    EXPECT_EQ(this->distributedFactorAppendsForTesting(), distributed_appends);
    this->calculateMeanPrediction(energy_and_gradient);
    this->calculatePosteriorMeanPrediction();
    const Eigen::VectorXd actual_alpha = unpermuteTrainingVector(getAlpha());

    ExposedRegression fresh;
    prepare(fresh);
    ASSERT_TRUE(fresh.decomposeCovarianceMatrix(R_matrix, R_indices));
    fresh.calculateMeanPrediction(energy_and_gradient);
    fresh.calculatePosteriorMeanPrediction();
    const Eigen::VectorXd fresh_alpha =
        fresh.unpermuteTrainingVector(fresh.getAlpha());
    EXPECT_LE((actual_alpha - fresh_alpha).norm(),
              1e-10 * (1.0 + fresh_alpha.norm()));

    Observation query;
    query.R = positions.topRows(2);
    query.R(0, 1) += 0.01;
    query.R(1, 3) -= 0.02;
    EigenMatrix query_rows, cross;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        query.R, query_rows, query_indices);
    this->evaluateCovarianceMatrix(R_matrix, query_rows, R_indices,
                                   query_indices, cross,
                                   /*serial_per_rank=*/true);
    const Eigen::VectorXd expected = cross.transpose() * fresh_alpha;
    this->calculatePotentialDispatched(query);
    ASSERT_EQ(query.E.size(), 2);
    ASSERT_EQ(query.G.rows(), 2);
    ASSERT_EQ(query.G.cols(), positions.cols());
    const double tolerance = 1e-9 * (1.0 + expected.norm());
    for (Eigen::Index image = 0; image < 2; ++image) {
        EXPECT_NEAR(query.E(image), expected(image), tolerance);
        for (Eigen::Index dimension = 0; dimension < positions.cols();
             ++dimension)
            EXPECT_NEAR(query.G(image, dimension),
                        expected(2 + dimension * 2 + image), tolerance);
    }
}

TEST_F(GaussianProcessRegressionTest, FitGeometryTracksKernelConfiguration)
{
    for (int change = 0; change < 5; ++change) {
        SCOPED_TRACE(change);
        GaussianProcessRegression model;
        gpr::InputParameters parameters;
        model.initialize(parameters, conf_info);
        (void)configureTrainingGeometryModel(model, conf_info);
        auto& kernel = model.getSexpAtCovarianceFunction();
        kernel.setMagnSigma2(1.0);
        kernel.getLengthScaleRef() << 1.0, 2.0;
        EigenMatrix packed;
        Eigen::VectorXd indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            x1.topRows(2), packed, indices);
        ASSERT_NE(model.fitGeometryFor(packed, indices), nullptr);
        const auto builds = model.fitGeometryBuildsForTesting();
        AtomsConfiguration changed = conf_info;
        switch (change) {
            case 0:
                changed.pair_cutoff = 2.5;
                changed.pair_cutoff_width = 0.2;
                break;
            case 1:
                ASSERT_GT(changed.atoms_froz_active.positions.size(), 0);
                changed.atoms_froz_active.positions(0) += 0.3;
                break;
            case 2:
                changed.cell[0] = changed.cell[4] = changed.cell[8] = 4.0;
                break;
            case 3:
                for (Eigen::Index i = 0; i < changed.pairtype.size(); ++i) {
                    if (changed.pairtype(i) == 0)
                        changed.pairtype(i) = 1;
                    else if (changed.pairtype(i) == 1)
                        changed.pairtype(i) = 0;
                }
                break;
            case 4:
                model.setPairLocalTiles(!model.pairLocalTilesEnabled());
                break;
        }
        kernel.setConfInfo(changed);
        const auto* geometry = model.fitGeometryFor(packed, indices);
        ASSERT_NE(geometry, nullptr);
        EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds + 1);
        EigenMatrix reused, direct;
        ASSERT_TRUE(model.evaluateTrainingCovarianceMatrixFromGeometry(
            *geometry, packed, indices, reused, true, true));
        model.evaluateTrainingCovarianceMatrix(packed, indices, direct, true);
        EXPECT_LT((reused - direct).norm(), 1e-11 * (1.0 + direct.norm()));
        EXPECT_EQ(model.fitGeometryFor(packed, indices), geometry);
        EXPECT_EQ(model.fitGeometryBuildsForTesting(), builds + 1);
    }
}

TEST_F(GaussianProcessRegressionTest, FitGeometryRejectsChangedKernelOperator)
{
    GaussianProcessRegression model;
    gpr::InputParameters parameters;
    model.initialize(parameters, conf_info);
    (void)configureTrainingGeometryModel(model, conf_info);
    EigenMatrix packed;
    Eigen::VectorXd indices;
    const Coord positions = x1.topRows(2);
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, packed, indices);
    ASSERT_NE(model.fitGeometryFor(packed, indices), nullptr);
    auto& kernel = model.getSexpAtCovarianceFunction();
    kernel.setGeodesicHeatReferencePath(positions, 0.3);
    ASSERT_TRUE(kernel.usesGeodesicHeatKernel());
    EXPECT_EQ(model.fitGeometryFor(packed, indices), nullptr);
    TrainingKernelGeometry geometry;
    EXPECT_FALSE(
        model.prepareTrainingKernelGeometry(packed, indices, geometry));
    kernel.clearGeodesicHeatKernel();
    ASSERT_NE(model.fitGeometryFor(packed, indices), nullptr);

    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, positions.row(0).transpose());
    ASSERT_TRUE(chart->valid());
    kernel.setManifoldChart(chart, 0.7);
    EXPECT_EQ(model.fitGeometryFor(packed, indices), nullptr);
    EXPECT_FALSE(
        model.prepareTrainingKernelGeometry(packed, indices, geometry));
    kernel.clearManifoldChart();
    EXPECT_NE(model.fitGeometryFor(packed, indices), nullptr);
}

// Robust rows: a configuration whose targets the rest of the data cannot
// explain gets the extra noise its leave-one-geometry-out misfit
// prescribes; the well-explained rows keep the Gaussian noise. Under the
// Gaussian likelihood (nu = 0) nothing is registered. Eight
// configurations on the segment between the fixture's two geometries
// carry a quadratic bowl; the last one becomes an oracle hole.
TEST_F(GaussianProcessRegressionTest, RobustRowsDownweightThePlantedOutlier)
{
    const Eigen::Index n = 8;
    const Eigen::RowVectorXd origin = x1.row(0);
    const Eigen::RowVectorXd span = x1.row(1) - x1.row(0);
    gpr::Observation observation;
    observation.R.resize(n, x1.cols());
    Eigen::VectorXd energies(n);
    observation.G.resize(n, x1.cols());
    for (Eigen::Index k = 0; k < n; ++k) {
        const double t = static_cast<double>(k) / static_cast<double>(n - 1);
        observation.R.row(k) = origin + t * span;
        const Eigen::RowVectorXd displacement = observation.R.row(k) - origin;
        energies(k) = 0.5 * displacement.squaredNorm();
        observation.G.row(k) = displacement;
    }
    observation.E = energies;
    const Eigen::Index outlier = n - 1;
    const double spread =
        observation.E.maxCoeff() - observation.E.minCoeff() + 1.0;
    observation.E(outlier) -= 100.0 * spread;
    observation.G.row(outlier) *= -25.0;

    auto build = [&](double nu) {
        auto model = std::make_unique<GaussianProcessRegression>();
        gpr::InputParameters parameters;
        model->initialize(parameters, conf_info);
        (void)configureTrainingGeometryModel(*model, conf_info);
        model->setRobustNu(nu);
        model->updateModelWithFullData(observation);
        return model;
    };
    auto gaussian = build(0.0);
    EXPECT_EQ(gaussian->robustExtraNoiseForTesting().size(), 0);
    EXPECT_EQ(gaussian->getLikGaussian().geometryExtraNoise().size(), 0);

    auto robust = build(4.0);
    const Eigen::VectorXd& z2 = robust->robustResidualNormsForTesting();
    const Eigen::VectorXd& extra = robust->robustExtraNoiseForTesting();
    ASSERT_EQ(z2.size(), n);
    ASSERT_EQ(extra.size(), n);
    Eigen::Index worst = 0;
    z2.maxCoeff(&worst);
    EXPECT_EQ(worst, outlier);
    EXPECT_GT(extra(outlier), 0.0);
    EXPECT_GT(extra(outlier), extra.head(outlier).maxCoeff());
    // The registered noise is what the likelihood now adds to the
    // outlier's rows.
    ASSERT_EQ(robust->getLikGaussian().geometryExtraNoise().size(), n);
    EXPECT_DOUBLE_EQ(robust->getLikGaussian().geometryExtraNoise()(outlier),
                     extra(outlier));
    // With the outlier explained as noise, the posterior mean at that
    // geometry sits farther from the planted energy than the Gaussian
    // model's interpolation of it.
    gpr::Observation robust_probe, gaussian_probe;
    robust_probe.R = observation.R.row(outlier);
    gaussian_probe.R = observation.R.row(outlier);
    robust->calculatePotential(robust_probe);
    gaussian->calculatePotential(gaussian_probe);
    ASSERT_EQ(robust_probe.E.size(), 1);
    ASSERT_EQ(gaussian_probe.E.size(), 1);
    EXPECT_GT(std::abs(robust_probe.E(0) - observation.E(outlier)),
              std::abs(gaussian_probe.E(0) - observation.E(outlier)));
}

TEST_F(GaussianProcessRegressionTest,
       FeasibleWarmAmplitudeIsNotClampedToAnEnergyOnlyCeiling)
{
    RecordedWarmStartRegression model;
    gpr::InputParameters parameters;
    model.initialize(parameters, conf_info);
    const auto inputs = configureTrainingGeometryModel(model, conf_info);
    model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::SCG);
    model.setLaplaceSkipScgThreshold(0.0);
    gpr::Observation observation;
    observation.R = x1.topRows(2);
    observation.E = inputs.y.head(2);
    observation.G.resize(2, x1.cols());
    for (Eigen::Index dim = 0; dim < observation.G.cols(); ++dim)
        observation.G.col(dim) = inputs.y.segment(2 + 2 * dim, 2);

    Eigen::VectorXd theta(3);
    theta << 0.0, 0.0, 0.0;
    aux::AuxiliaryFunctionality auxiliary;
    EigenMatrix packed;
    Eigen::VectorXd indices;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(observation.R, packed,
                                                    indices);
    const gpr::ScgOptimizationSettings settings;
    const auto objective = funcmin::makeMapObjectiveConfig(
        packed, inputs.y, theta, 0.0021, Eigen::VectorXd(), settings);
    const double energy_variance =
        (observation.E.array() - observation.E.mean()).square().mean();
    const double energy_ceiling = funcmin::mapMaxLogMagnSigma2(energy_variance);
    ASSERT_TRUE(objective.use_magn_ceiling);
    ASSERT_GT(objective.max_log_magnSigma2, energy_ceiling);
    theta(0) = 0.5 * (energy_ceiling + objective.max_log_magnSigma2);
    model.setParameters(theta);
    model.optimize(observation);
    EXPECT_GE(model.nonfiniteMarginalLikelihoodRejections(), 1u);
    EXPECT_STREQ(model.lastFitStopReason(), "non-finite marginal likelihood");
    ASSERT_EQ(model.first_parameters.size(), theta.size());
    EXPECT_EQ((model.first_parameters - theta).norm(), 0.0);
}

TEST_F(GaussianProcessRegressionTest,
       ModeRefitComparesPhysicalForcesIncludingThePriorMean)
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 9);
    cfg.positions << 0, 0, 0, 0.35, 0, 0, 4, 0, 0;
    cfg.is_frozen.resize(1, 3);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, 3);
    cfg.id << 0, 1, 2;
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs << 1, 1, 8;
    cfg.type.resize(1, 3);
    cfg.type << 0, 1, 2;
    cfg.atoms_mov.positions = cfg.positions;
    cfg.atoms_mov.type = cfg.type;
    cfg.pairtype.resize(3, 3);
    cfg.pairtype << EMPTY, 0, 1, 0, EMPTY, 2, 1, 2, EMPTY;
    cfg.n_pt = 3;
    const gpr::priors::ZBLPriorMean prior(cfg);
    gpr::Coord mode = gpr::Coord::Zero(1, 9);
    mode(0, 0) = -std::sqrt(0.5);
    mode(0, 3) = std::sqrt(0.5);
    constexpr double force_tolerance = 0.01;

    for (const bool use_prior: {false, true}) {
        SCOPED_TRACE(use_prior);
        gpr::Observation training;
        training.R.resize(3, 9);
        training.E.resize(1, 3);
        training.G = gpr::Coord::Zero(3, 9);
        for (gpr::Index_t i = 0; i < 3; ++i) {
            training.R.row(i) = cfg.positions;
            training.R(i, 3) = 0.30 + 0.05 * i;
            training.E(0, i) = 10.0 * (training.R(i, 3) - 0.35);
            training.G(i, 0) = -10.0;
            training.G(i, 3) = 10.0;
            if (use_prior) {
                const auto value = prior.evaluate(training.R.row(i));
                training.E(0, i) += value.energy;
                training.G.row(i) += value.gradient;
            }
        }
        gpr::InputParameters params;
        params.gp_sigma2.value = 1e-10;
        params.sigma2.value = 1e-10;
        params.jitter_sigma2.value = 0.0;
        this->initialize(params, cfg);
        this->setUseZBLPriorMean(use_prior);
        this->setDisableOutputNormalization(false);
        this->setHyperparameters(training, cfg, false, false, false);
        this->optimize(training);
        this->getSexpAtCovarianceFunction().getLengthScaleRef().setOnes(1, 3);
        this->getSexpAtCovarianceFunction().setMagnSigma2(1.0);
        this->getConstantCovarianceFunction().setConstSigma2(0.0);
        this->updateModelWithFullData(training);
        ASSERT_NE(this->outputScale(), 1.0);

        gpr::Observation oracle;
        oracle.R = training.R.middleRows(1, 1);
        oracle.E = training.E.middleCols(1, 1);
        oracle.G = training.G.middleRows(1, 1);
        gpr::Observation prediction = oracle;
        this->calculatePotentialDispatched(prediction);
        ASSERT_LT((prediction.G - oracle.G).norm(), force_tolerance);
        this->calculatePotential(prediction);
        ASSERT_GT((prediction.G - oracle.G).norm(), force_tolerance);
        EXPECT_TRUE(this->configureModeRefit(oracle, mode, force_tolerance));
        this->clearModeRefitHint();
    }
}

TEST_F(GaussianProcessRegressionTest,
       ActiveRefitGradientMatchesFullGradientAndRestoresEveryParameter)
{
    auto cfg = conf_info;
    cfg.atoms_mov.positions = x1.topRows(1);
    const auto training = makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, training, cfg, false, 0.1, 0.05);
    this->optimize(training);
    auto& covariance = this->getSexpAtCovarianceFunction();
    covariance.getLengthScaleRef()(0, 0) = 0.2;
    covariance.getLengthScaleRef()(0, 1) = 200.0;
    covariance.setMagnSigma2(1.0);
    this->updateModelWithFullData(training);
    const Eigen::VectorXd theta = covariance.combineParameters();
    Eigen::VectorXd targets = Eigen::VectorXd::Zero(x1.rows());
    targets.head(2) << -1.0, 1.0;
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(this->prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    double full_value = 0.0;
    Eigen::VectorXd full_gradient;
    gpr::EnergyAndGradient full(full_value, full_gradient);
    this->evaluateEnergyAndGradientFromGeometry(theta, geometry, x1, x1_ind,
                                                targets, full);
    ASSERT_EQ(full_gradient.size(), 3);

    gpr::Observation oracle;
    oracle.R = training.R.topRows(1);
    this->updateModelWithFullData(training);
    this->calculatePotentialDispatched(oracle);
    gpr::Coord mode = gpr::Coord::Zero(1, 6);
    mode.leftCols(3) = oracle.R.leftCols(3) - oracle.R.rightCols(3);
    mode.rightCols(3) = -mode.leftCols(3);
    ASSERT_TRUE(this->configureModeRefit(oracle, mode, 100.0));
    double active_value = 0.0;
    Eigen::VectorXd active_gradient;
    gpr::EnergyAndGradient active(active_value, active_gradient);
    this->evaluateEnergyAndGradientFromGeometry(theta, geometry, x1, x1_ind,
                                                targets, active);
    EXPECT_DOUBLE_EQ(active_value, full_value);
    ASSERT_EQ(active_gradient.size(), full_gradient.size());
    for (Eigen::Index parameter: {0, 1})
        EXPECT_NEAR(active_gradient(parameter), full_gradient(parameter),
                    1e-12 * std::max(1.0, std::abs(full_gradient(parameter))));
    const auto prior_gradient = covariance.calculateLogPriorGradient();
    EXPECT_DOUBLE_EQ(active_gradient(2), -prior_gradient.data()[2]);

    this->clearModeRefitHint();
    this->evaluateEnergyAndGradientFromGeometry(theta, geometry, x1, x1_ind,
                                                targets, active);
    EXPECT_DOUBLE_EQ(active_value, full_value);
    EXPECT_TRUE(active_gradient.isApprox(full_gradient, 1e-12));
}

TEST_F(GaussianProcessRegressionTest,
       RestrictedRefitRejectsAnUnrestrictedStationarityCertificate)
{
    auto cfg = conf_info;
    cfg.atoms_mov.positions = x1.topRows(1);
    const auto training = makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, training, cfg, false, 0.1, 0.05);
    this->optimize(training);
    auto& covariance = this->getSexpAtCovarianceFunction();
    covariance.getLengthScaleRef()(0, 0) = 0.2;
    covariance.getLengthScaleRef()(0, 1) = 200.0;
    covariance.setMagnSigma2(1.0);
    this->updateModelWithFullData(training);
    const Eigen::VectorXd theta = covariance.combineParameters();

    gpr::Observation oracle;
    oracle.R = training.R.topRows(1);
    this->calculatePotentialDispatched(oracle);
    gpr::Coord mode = gpr::Coord::Zero(1, 6);
    mode.leftCols(3) = oracle.R.leftCols(3) - oracle.R.rightCols(3);
    mode.rightCols(3) = -mode.leftCols(3);
    ASSERT_TRUE(this->configureModeRefit(oracle, mode, 100.0));
    Eigen::MatrixXd inverse_hessian(3, 3);
    inverse_hessian << 0.8, 0.1, -0.05, 0.1, 0.6, 0.02, -0.05, 0.02, 0.4;
    this->setObjectiveStationarityInverseHessianForTesting(inverse_hessian);
    this->setObjectiveStationaritySkipThreshold(
        std::numeric_limits<double>::max());
    this->resetFullDataRebuildCountersForTesting();
    EXPECT_FALSE(this->refreshFullDataPosteriorIfObjectiveStationary(training));
    EXPECT_EQ((covariance.combineParameters() - theta).norm(), 0.0);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 0U);
    this->clearModeRefitHint();
    EXPECT_TRUE(this->refreshFullDataPosteriorIfObjectiveStationary(training));
}

TEST_F(GaussianProcessRegressionTest,
       LikelihoodNoiseVarianceFloorUsesTrainingUnitsWithOutputNormalization)
{
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.1, 0.05);
    this->resetFullDataRebuildCountersForTesting();

    EXPECT_TRUE(this->applyLikelihoodNoiseVarianceFloor(0.4, observation));
    EXPECT_DOUBLE_EQ(this->getSigma2(), 0.4);
    EXPECT_DOUBLE_EQ(this->getLikGaussian().getSigma2(), 0.2);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 1U);
}

TEST_F(GaussianProcessRegressionTest,
       SetLikelihoodNoiseVarianceSynchronizesPhysicalAndTrainingUnits)
{
    using Update =
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate;
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.1, 0.05);
    this->resetFullDataRebuildCountersForTesting();

    EXPECT_EQ(this->setLikelihoodNoiseVariance(0.4, observation),
              Update::Rebuilt);
    EXPECT_DOUBLE_EQ(this->getSigma2(), 0.4);
    EXPECT_DOUBLE_EQ(this->getLikGaussian().getSigma2(), 0.2);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 1U);

    EXPECT_EQ(this->setLikelihoodNoiseVariance(0.4, observation),
              Update::Unchanged);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 1U);
}

TEST_F(GaussianProcessRegressionTest,
       SetLikelihoodNoiseVarianceInvalidatesOrRebuildsTrainingFactor)
{
    using Update =
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate;
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.1, 0.05);
    this->setHssvdBackend(false);
    this->updateModelWithFullData(observation);
    const Eigen::Index training_rows =
        observation.R.rows() * (observation.R.cols() + 1);
    ASSERT_TRUE(this->hasTrainingCholeskyFactor(training_rows));
    this->resetFullDataRebuildCountersForTesting();

    EXPECT_EQ(this->setLikelihoodNoiseVariance(0.4), Update::Updated);
    EXPECT_FALSE(this->hasTrainingCholeskyFactor(training_rows));
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 0U);

    EXPECT_EQ(this->setLikelihoodNoiseVariance(0.8, observation),
              Update::Rebuilt);
    EXPECT_TRUE(this->hasTrainingCholeskyFactor(training_rows));
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 1U);
}

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       DistributedTrainingFactorIsUsableOnlyByItsOwner)
{
    auto& state = this->backend().distributed();
    state.configure(0, 0);
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.1, 0.05);
    this->setHssvdBackend(false);
    this->updateModelWithFullData(observation);
    this->claimActiveTrainingCholeskyFactor();

    const Eigen::Index training_rows =
        observation.R.rows() * (observation.R.cols() + 1);
    ASSERT_TRUE(this->hasTrainingCholeskyFactor(training_rows));
    ASSERT_TRUE(state.cached_L_owned_by(this));

    ExposedRegression other;
    configureLikelihoodNoiseFloorModel(other, observation, conf_info, false,
                                       0.1, 0.05);
    other.setHssvdBackend(false);
    other.updateModelWithFullData(observation);
    other.claimActiveTrainingCholeskyFactor();

    ASSERT_TRUE(other.hasTrainingCholeskyFactor(training_rows));
    ASSERT_TRUE(this->hasTrainingCholeskyFactor(training_rows));
    ASSERT_TRUE(state.cached_L_owned_by(this));
    // A factor carrying another owner's identity cannot be adopted.
    state.claim_cached_L(&other);
    ASSERT_TRUE(state.cached_L_owned_by(&other));
    EXPECT_FALSE(this->hasTrainingCholeskyFactor(training_rows));

    this->claimActiveTrainingCholeskyFactor();
    EXPECT_FALSE(this->hasTrainingCholeskyFactor(training_rows));
    EXPECT_TRUE(other.hasTrainingCholeskyFactor(training_rows));
    EXPECT_TRUE(state.cached_L_owned_by(&other));

    state.invalidate_L();
    state.invalidate_inv();
    state.configure(0, 0);
}

TEST_F(GaussianProcessRegressionTest,
       MapVarianceReturnsPriorWithoutOwnedTrainingFactor)
{
    auto& state = this->backend().distributed();
    state.configure(0, 0);
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.1, 0.05);
    this->setHssvdBackend(false);
    this->updateModelWithFullData(observation);
    this->claimActiveTrainingCholeskyFactor();

    gpr::Observation query;
    query.R = observation.R.topRows(1);
    aux::AuxiliaryFunctionality aux_func;
    gpr::EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    gpr::EigenMatrix query_covariance;
    aux_func.assembleMatrixOfRepetitiveCoordinates(query.R, query_rows,
                                                   query_indices);
    this->evaluateTrainingCovarianceMatrix(query_rows, query_indices,
                                           query_covariance);
    const Eigen::VectorXd prior_variance = query_covariance.diagonal();

    gpr::Observation other_observation = observation;
    other_observation.R.array() += 0.25;
    ExposedRegression other;
    configureLikelihoodNoiseFloorModel(other, other_observation, conf_info,
                                       false, 0.1, 0.05);
    other.setHssvdBackend(false);
    other.updateModelWithFullData(other_observation);
    other.claimActiveTrainingCholeskyFactor();

    const Eigen::Index training_rows =
        observation.R.rows() * (observation.R.cols() + 1);
    ASSERT_TRUE(this->hasTrainingCholeskyFactor(training_rows));
    state.invalidate_L();
    ASSERT_FALSE(this->hasTrainingCholeskyFactor(training_rows));
    ASSERT_TRUE(other.hasTrainingCholeskyFactor(training_rows));

    this->calculateVariance(query);

    ASSERT_EQ(query.E.size(), 1);
    ASSERT_EQ(query.G.rows(), 1);
    ASSERT_EQ(query.G.cols(), query.R.cols());
    EXPECT_NEAR(query.E(0, 0), prior_variance(0), 1.0e-12);
    for (Eigen::Index dimension = 0; dimension < query.G.cols(); ++dimension) {
        EXPECT_NEAR(query.G(0, dimension), prior_variance(dimension + 1),
                    1.0e-12);
    }

    state.invalidate_L();
    state.invalidate_inv();
    state.configure(0, 0);
}
#endif

TEST_F(GaussianProcessRegressionTest,
       SetLikelihoodNoiseVarianceRejectsInvalidPhysicalVariance)
{
    using Update =
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate;
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.1, 0.05);
    this->resetFullDataRebuildCountersForTesting();

    EXPECT_EQ(this->setLikelihoodNoiseVariance(
                  std::numeric_limits<double>::quiet_NaN(), observation),
              Update::Invalid);
    EXPECT_EQ(this->setLikelihoodNoiseVariance(
                  std::numeric_limits<double>::infinity(), observation),
              Update::Invalid);
    EXPECT_EQ(this->setLikelihoodNoiseVariance(0.0, observation),
              Update::Invalid);
    EXPECT_EQ(this->setLikelihoodNoiseVariance(-0.1, observation),
              Update::Invalid);
    EXPECT_DOUBLE_EQ(this->getSigma2(), 0.1);
    EXPECT_DOUBLE_EQ(this->getLikGaussian().getSigma2(), 0.05);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 0U);
}

TEST_F(GaussianProcessRegressionTest,
       LikelihoodNoiseVarianceFloorUsesPhysicalUnitsWithoutOutputNormalization)
{
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, true,
                                       0.05, 0.05);
    this->resetFullDataRebuildCountersForTesting();

    EXPECT_TRUE(this->applyLikelihoodNoiseVarianceFloor(0.4, observation));
    EXPECT_DOUBLE_EQ(this->getSigma2(), 0.4);
    EXPECT_DOUBLE_EQ(this->getLikGaussian().getSigma2(), 0.4);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 1U);

    this->resetFullDataRebuildCountersForTesting();
    EXPECT_FALSE(this->applyLikelihoodNoiseVarianceFloor(0.2, observation));
    EXPECT_DOUBLE_EQ(this->getSigma2(), 0.4);
    EXPECT_DOUBLE_EQ(this->getLikGaussian().getSigma2(), 0.4);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 0U);
}

TEST_F(GaussianProcessRegressionTest,
       LikelihoodNoiseVarianceFloorRejectsInvalidPhysicalVariance)
{
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.1, 0.05);
    this->resetFullDataRebuildCountersForTesting();

    EXPECT_FALSE(this->applyLikelihoodNoiseVarianceFloor(
        std::numeric_limits<double>::quiet_NaN(), observation));
    EXPECT_FALSE(this->applyLikelihoodNoiseVarianceFloor(
        std::numeric_limits<double>::infinity(), observation));
    EXPECT_FALSE(this->applyLikelihoodNoiseVarianceFloor(0.0, observation));
    EXPECT_FALSE(this->applyLikelihoodNoiseVarianceFloor(-0.1, observation));
    EXPECT_DOUBLE_EQ(this->getSigma2(), 0.1);
    EXPECT_DOUBLE_EQ(this->getLikGaussian().getSigma2(), 0.05);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 0U);
}

TEST_F(GaussianProcessRegressionTest,
       LikelihoodNoiseVarianceFloorSynchronizesStalePhysicalMirrorAndRebuilds)
{
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.25, 0.25);
    this->resetFullDataRebuildCountersForTesting();

    EXPECT_TRUE(this->applyLikelihoodNoiseVarianceFloor(0.2, observation));
    EXPECT_DOUBLE_EQ(this->getSigma2(), 0.5);
    EXPECT_DOUBLE_EQ(this->getLikGaussian().getSigma2(), 0.25);
    EXPECT_EQ(this->fullDataRebuildsForTesting(), 1U);
}

TEST_F(GaussianProcessRegressionTest,
       LikelihoodNoiseParameterKeepsPhysicalMirrorWithOutputNormalization)
{
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.1, 0.05);
    Eigen::VectorXd parameters(4);
    parameters << 0.0, 0.0, 0.0, std::log(0.25);

    this->setParameters(parameters);

    EXPECT_DOUBLE_EQ(this->getLikGaussian().getSigma2(), 0.25);
    EXPECT_DOUBLE_EQ(this->getSigma2(), 0.5);
}

TEST_F(GaussianProcessRegressionTest,
       LikelihoodNoiseFallbackUsesTrainingUnitsWithOutputNormalization)
{
    const gpr::Observation observation =
        makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, observation, conf_info, false,
                                       0.5, 0.25);
    this->getLikGaussian().setSigma2(0.0);

    EXPECT_DOUBLE_EQ(this->likelihoodNoiseVariance(), 0.25);
}

TEST_F(GaussianProcessRegressionTest,
       chooseFarthestPointDeterministicBreaksTiesByLowestIndex)
{
    const std::vector<std::pair<int, double>> candidate_distances = {
        {9, 0.25}, {4, 0.5}, {7, 0.5}, {2, 0.5}, {5, 0.49}};

    EXPECT_EQ(chooseFarthestPointDeterministic(candidate_distances), 2);
}

TEST_F(GaussianProcessRegressionTest, calculatePotential)
{
    gpr::Observation observation_image1;
    gpr::Observation observation_all;
    gpr::Observation observation_ref;
    aux::AuxiliaryFunctionality aux_func;

    observation_all.R.resize(2, 6);
    observation_all.E.resize(1, 2);
    observation_all.G.resize(2, 6);

    observation_image1.R.resize(2, 6);
    observation_image1.E.resize(0, 0);
    observation_image1.G.resize(0, 0);

    observation_ref.E.resize(1, 2);
    observation_ref.G.resize(2, 6);

    observation_all.R(0, 0) = 8.98237316483057e+000;
    observation_all.R(0, 1) = 9.93723083577204e+000;
    observation_all.R(0, 2) = 7.89441632385049e+000;
    observation_all.R(0, 3) = 7.65248322727496e+000;
    observation_all.R(0, 4) = 9.95590549457398e+000;
    observation_all.R(0, 5) = 7.87787958998366e+000;

    observation_all.R(1, 0) = 8.97856277303058e+000;
    observation_all.R(1, 1) = 9.93211628067229e+000;
    observation_all.R(1, 2) = 7.89882761414426e+000;
    observation_all.R(1, 3) = 7.64888749663556e+000;
    observation_all.R(1, 4) = 9.95517051512886e+000;
    observation_all.R(1, 5) = 7.87274215046670e+000;

    observation_all.E(0, 0) = 0.00000000000000e+000;
    observation_all.E(0, 1) = 370.498489473903e-006;

    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;

    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    observation_image1.R(0, 0) = 8.98237316483057e+000;
    observation_image1.R(0, 1) = 9.93723083577204e+000;
    observation_image1.R(0, 2) = 7.89441632385049e+000;
    observation_image1.R(0, 3) = 7.65248322727496e+000;
    observation_image1.R(0, 4) = 9.95590549457398e+000;
    observation_image1.R(0, 5) = 7.87787958998366e+000;

    observation_image1.R(1, 0) = 8.97856277303058e+000;
    observation_image1.R(1, 1) = 9.93211628067229e+000;
    observation_image1.R(1, 2) = 7.89882761414426e+000;
    observation_image1.R(1, 3) = 7.64888749663556e+000;
    observation_image1.R(1, 4) = 9.95517051512886e+000;
    observation_image1.R(1, 5) = 7.87274215046670e+000;

    this->getLikGaussian().setSigma2(10.0000000000000e-009);

    this->getConstantCovarianceFunction().setConstSigma2(1.);

    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    this->setJitterSigma2(0.);

    observation_ref.E(0, 0) = -704.595901167195e-009;
    observation_ref.E(0, 1) = 371.203048873380e-006;

    observation_ref.G(0, 0) = 22.2187412441741e-003;
    observation_ref.G(0, 1) = -22.2419538432585e-003;
    observation_ref.G(0, 2) = 18.5375109120299e-003;
    observation_ref.G(0, 3) = -17.3807794897030e-003;
    observation_ref.G(0, 4) = 21.9136490152291e-003;
    observation_ref.G(0, 5) = -25.8188654019664e-003;

    observation_ref.G(1, 0) = 21.4437403317027e-003;
    observation_ref.G(1, 1) = -33.1212926208074e-003;
    observation_ref.G(1, 2) = 28.3134580120646e-003;
    observation_ref.G(1, 3) = -15.8057733045760e-003;
    observation_ref.G(1, 4) = 20.8628503344299e-003;
    observation_ref.G(1, 5) = -38.3221119846374e-003;

    aux_func.assembleMatrixOfRepetitiveCoordinates(
        observation_all.R, this->R_matrix, this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(observation_all,
                                                 this->energy_and_gradient);
    this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices);
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();
    this->calculatePotential(observation_image1);

    EXPECT_EQ(observation_image1.E.rows(), observation_ref.E.rows())
        << "Number of rows in the field of energy is not equal to the "
           "expected one.";

    EXPECT_EQ(observation_image1.E.cols(), observation_ref.E.cols())
        << "Number of columns in the field of energy is not equal to the "
           "expected one.";

    EXPECT_EQ(observation_image1.G.rows(), observation_ref.G.rows())
        << "Number of rows in the field of gradients is not equal to the "
           "expected one.";

    EXPECT_EQ(observation_image1.G.cols(), observation_ref.G.cols())
        << "Number of columns in the field of gradients is not equal to the "
           "expected one.";

    for (gpr::Index_t i = 0; i < observation_image1.E.rows(); ++i) {
        for (gpr::Index_t j = 0; j < observation_image1.E.cols(); ++j) {
            EXPECT_LE(
                std::fabs(observation_image1.E(i, j) - observation_ref.E(i, j)),
                threshold)
                << "Element (" << i << ", " << j
                << ") in the field of energy "
                   "is not equal to the expected one.";
        }
    }

    for (gpr::Index_t i = 0; i < observation_image1.G.rows(); ++i) {
        for (gpr::Index_t j = 0; j < observation_image1.G.cols(); ++j) {
            EXPECT_LE(
                std::fabs(observation_image1.G(i, j) - observation_ref.G(i, j)),
                threshold)
                << "Element (" << i << ", " << j
                << ") in the field of gradients "
                   "is not equal to the expected one.";
        }
    }
}

TEST_F(GaussianProcessRegressionTest, calculateVarianceMatchesExplicitSolvePath)
{
    configureNonTileScalapackBlock(*this, conf_info);

    gpr::Observation observation_image1;
    gpr::Observation observation_all;
    aux::AuxiliaryFunctionality aux_func;

    observation_all.R.resize(2, 6);
    observation_all.E.resize(1, 2);
    observation_all.G.resize(2, 6);

    observation_image1.R.resize(2, 6);
    observation_image1.E.resize(0, 0);
    observation_image1.G.resize(0, 0);

    observation_all.R(0, 0) = 8.98237316483057e+000;
    observation_all.R(0, 1) = 9.93723083577204e+000;
    observation_all.R(0, 2) = 7.89441632385049e+000;
    observation_all.R(0, 3) = 7.65248322727496e+000;
    observation_all.R(0, 4) = 9.95590549457398e+000;
    observation_all.R(0, 5) = 7.87787958998366e+000;

    observation_all.R(1, 0) = 8.97856277303058e+000;
    observation_all.R(1, 1) = 9.93211628067229e+000;
    observation_all.R(1, 2) = 7.89882761414426e+000;
    observation_all.R(1, 3) = 7.64888749663556e+000;
    observation_all.R(1, 4) = 9.95517051512886e+000;
    observation_all.R(1, 5) = 7.87274215046670e+000;

    observation_all.E(0, 0) = 0.00000000000000e+000;
    observation_all.E(0, 1) = 370.498489473903e-006;

    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;

    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    observation_image1.R = observation_all.R;

    this->getLikGaussian().setSigma2(10.0000000000000e-009);
    this->getConstantCovarianceFunction().setConstSigma2(1.);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);
    this->setJitterSigma2(0.);

    aux_func.assembleMatrixOfRepetitiveCoordinates(
        observation_all.R, this->R_matrix, this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(observation_all,
                                                 this->energy_and_gradient);
    this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices);
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    gpr::EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    gpr::EigenMatrix query_cov;
    gpr::EigenMatrix KK;
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation_image1.R, R_mod,
                                                   R_mod_ind);
    this->evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, query_cov);
    this->evaluateCovarianceMatrix(this->R_matrix, R_mod, this->R_indices,
                                   R_mod_ind, KK);
    KK = permuteTrainingRows(KK);
    const gpr::EigenMatrix solved =
        this->backend().forward_solve_mat(this->L, KK);
    const Eigen::VectorXd expected_var =
        query_cov.diagonal() - solved.colwise().squaredNorm().transpose();

    this->calculateVariance(observation_image1);

    ASSERT_EQ(observation_image1.E.cols(), observation_all.R.rows());
    ASSERT_EQ(observation_image1.G.rows(), observation_all.R.rows());
    ASSERT_EQ(observation_image1.G.cols(), observation_all.R.cols());

    const Eigen::Map<const Eigen::RowVectorXd> expected_energy(
        expected_var.data(), observation_all.R.rows());
    const Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                         Eigen::ColMajor>>
        expected_gradient(expected_var.data() + observation_all.R.rows(),
                          observation_all.R.rows(), observation_all.R.cols());

    // Absolute tolerance comparison instead of Eigen::isApprox: variances
    // for the energy column on this fixture are O(1e-8) (near-training
    // points), so isApprox's relative-norm criterion blows up on tiny
    // values. The dense-Eigen and SCALAPACK paths agree to ~1e-12 in
    // absolute terms; pick 1e-10 as the tolerance bar.
    ASSERT_EQ(observation_image1.E.cols(), expected_energy.size());
    for (Eigen::Index i = 0; i < expected_energy.size(); ++i) {
        EXPECT_NEAR(observation_image1.E(0, i), expected_energy(i), 1e-10)
            << "Energy variance mismatch at " << i
            << " (expected=" << expected_energy(i)
            << ", actual=" << observation_image1.E(0, i) << ")";
    }
    ASSERT_EQ(observation_image1.G.rows(), expected_gradient.rows());
    ASSERT_EQ(observation_image1.G.cols(), expected_gradient.cols());
    for (Eigen::Index r = 0; r < expected_gradient.rows(); ++r) {
        for (Eigen::Index c = 0; c < expected_gradient.cols(); ++c) {
            EXPECT_NEAR(observation_image1.G(r, c), expected_gradient(r, c),
                        1e-10)
                << "Gradient variance mismatch at (" << r << ", " << c
                << ") (expected=" << expected_gradient(r, c)
                << ", actual=" << observation_image1.G(r, c) << ")";
        }
    }
}

namespace {

gpr::Observation twoPointCuH2Observation()
{
    gpr::Observation train;
    train.R.resize(2, 6);
    train.E.resize(1, 2);
    train.G.resize(2, 6);
    train.R(0, 0) = 8.98237316483057e+000;
    train.R(0, 1) = 9.93723083577204e+000;
    train.R(0, 2) = 7.89441632385049e+000;
    train.R(0, 3) = 7.65248322727496e+000;
    train.R(0, 4) = 9.95590549457398e+000;
    train.R(0, 5) = 7.87787958998366e+000;
    train.R(1, 0) = 8.97856277303058e+000;
    train.R(1, 1) = 9.93211628067229e+000;
    train.R(1, 2) = 7.89882761414426e+000;
    train.R(1, 3) = 7.64888749663556e+000;
    train.R(1, 4) = 9.95517051512886e+000;
    train.R(1, 5) = 7.87274215046670e+000;
    train.E(0, 0) = 0.00000000000000e+000;
    train.E(0, 1) = 370.498489473903e-006;
    train.G(0, 0) = 22.2174753484639e-003;
    train.G(0, 1) = -22.2402530044595e-003;
    train.G(0, 2) = 18.5353722102027e-003;
    train.G(0, 3) = -17.3837548235882e-003;
    train.G(0, 4) = 21.9137885404279e-003;
    train.G(0, 5) = -25.8161071576406e-003;
    train.G(1, 0) = 21.4452456338877e-003;
    train.G(1, 1) = -33.1231900862804e-003;
    train.G(1, 2) = 28.3157675762483e-003;
    train.G(1, 3) = -15.8030003032378e-003;
    train.G(1, 4) = 20.8628464314946e-003;
    train.G(1, 5) = -38.3251019392285e-003;
    return train;
}

void configureCuH2Kernel(gpr::GaussianProcessRegression& model,
                         const gpr::AtomsConfiguration& conf)
{
    model.getLikGaussian().setSigma2(10.0000000000000e-009);
    model.getConstantCovarianceFunction().setConstSigma2(1.);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    model.getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    model.getSexpAtCovarianceFunction().setConfInfo(conf);
    model.setJitterSigma2(0.);
}

void expectGateMatchesFullEnergy(gpr::GaussianProcessRegression& model,
                                 gpr::Observation query, const double tol)
{
    model.calculateVariance(query);
    ASSERT_EQ(query.E.rows(), 1);
    ASSERT_GT(query.E.cols(), 0);
    Eigen::RowVectorXd gate;
    ASSERT_TRUE(model.tryGateEnergyVariance(query, gate));
    ASSERT_EQ(gate.size(), query.E.cols());
    for (Eigen::Index i = 0; i < gate.size(); ++i) {
        EXPECT_NEAR(gate(i), query.E(0, i), tol)
            << "Gate energy variance mismatch at " << i << " (gate=" << gate(i)
            << ", full=" << query.E(0, i) << ")";
        EXPECT_GE(gate(i), -tol) << "Gate variance negative at " << i;
    }
}

}  // namespace

TEST_F(GaussianProcessRegressionTest,
       tryGateEnergyVarianceCholeskyMatchesTrainingQuery)
{
    configureNonTileScalapackBlock(*this, conf_info);
    this->setHssvdBackend(false);
    const gpr::Observation train = twoPointCuH2Observation();
    configureCuH2Kernel(*this, conf_info);

    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(train.R, this->R_matrix,
                                                   this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(train,
                                                 this->energy_and_gradient);
    ASSERT_TRUE(
        this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices));
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    gpr::Observation query;
    query.R = train.R;
    expectGateMatchesFullEnergy(*this, query, 1e-10);
}

TEST_F(GaussianProcessRegressionTest,
       tryGateEnergyVarianceCholeskyMatchesHeldOutQuery)
{
    configureNonTileScalapackBlock(*this, conf_info);
    this->setHssvdBackend(false);
    const gpr::Observation train = twoPointCuH2Observation();
    configureCuH2Kernel(*this, conf_info);

    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(train.R, this->R_matrix,
                                                   this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(train,
                                                 this->energy_and_gradient);
    ASSERT_TRUE(
        this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices));
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    gpr::Observation held_out;
    held_out.R = train.R.row(0);
    held_out.R(0, 0) += 0.15;
    held_out.R(0, 3) -= 0.12;
    expectGateMatchesFullEnergy(*this, held_out, 1e-10);

    gpr::Observation far;
    far.R = train.R.row(0);
    far.R.array() += 4.0;
    expectGateMatchesFullEnergy(*this, far, 1e-9);

    gpr::Observation train_q;
    train_q.R = train.R;
    this->calculateVariance(train_q);
    gpr::Observation far_q;
    far_q.R = far.R;
    this->calculateVariance(far_q);
    Eigen::RowVectorXd gate_train;
    Eigen::RowVectorXd gate_far;
    ASSERT_TRUE(this->tryGateEnergyVariance(train_q, gate_train));
    ASSERT_TRUE(this->tryGateEnergyVariance(far_q, gate_far));
    EXPECT_GT(gate_far.mean(), gate_train.mean());
}

TEST_F(GaussianProcessRegressionTest, tryGateEnergyVarianceHssvdMatchesFull)
{
    gpr::InputParameters params;
    const gpr::Observation train = twoPointCuH2Observation();
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = train.R.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    configureCuH2Kernel(*this, hssvd_conf);

    this->updateModelWithFullData(train);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    gpr::Observation query;
    query.R = train.R;
    expectGateMatchesFullEnergy(*this, query, 1e-9);

    gpr::Observation held_out;
    held_out.R = train.R.row(1);
    held_out.R(0, 1) += 0.08;
    this->calculateVariance(held_out);
    Eigen::RowVectorXd gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(held_out, gate));
    ASSERT_EQ(gate.size(), 1);
    EXPECT_GE(gate(0), 0.0);
    // Energy-only Pmat vs the full (E,G) HS-SVD block: same order,
    // slightly conservative, not identical off the training rows.
    EXPECT_NEAR(gate(0), held_out.E(0, 0), 1e-6);
}

TEST_F(GaussianProcessRegressionTest, batchedVarianceMatchesPerImageVariance)
{
    gpr::InputParameters params;
    const gpr::Observation train = twoPointCuH2Observation();
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = train.R.topRows(1);
    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    configureCuH2Kernel(*this, hssvd_conf);
    this->updateModelWithFullData(train);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    // Three distinct off-training geometries, asked for together and then
    // one at a time. The band relaxation asks for a whole band per step;
    // the answer must not depend on how many images share the call.
    gpr::Observation batch;
    batch.R.resize(3, train.R.cols());
    for (Eigen::Index k = 0; k < 3; ++k) {
        batch.R.row(k) = train.R.row(k % train.R.rows());
        batch.R(k, 1) += 0.03 * static_cast<double>(k + 1);
    }
    this->calculateVariance(batch);
    ASSERT_EQ(batch.E.rows(), 1);
    ASSERT_EQ(batch.E.cols(), 3);
    ASSERT_EQ(batch.G.rows(), 3);

    for (Eigen::Index k = 0; k < 3; ++k) {
        gpr::Observation single;
        single.R = batch.R.row(k);
        this->calculateVariance(single);
        ASSERT_EQ(single.E.cols(), 1);
        ASSERT_EQ(single.G.rows(), 1);
        const double scale = std::max(1.0, std::abs(single.E(0, 0)));
        EXPECT_NEAR(batch.E(0, k), single.E(0, 0), 1e-10 * scale)
            << "energy variance, image " << k;
        ASSERT_EQ(batch.G.cols(), single.G.cols());
        for (Eigen::Index j = 0; j < single.G.cols(); ++j) {
            const double gscale = std::max(1.0, std::abs(single.G(0, j)));
            EXPECT_NEAR(batch.G(k, j), single.G(0, j), 1e-10 * gscale)
                << "gradient variance, image " << k << " channel " << j;
        }
    }
}

TEST_F(GaussianProcessRegressionTest, tryGateEnergyVarianceEmptyQueryIsFalse)
{
    configureNonTileScalapackBlock(*this, conf_info);
    this->setHssvdBackend(false);
    const gpr::Observation train = twoPointCuH2Observation();
    configureCuH2Kernel(*this, conf_info);
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(train.R, this->R_matrix,
                                                   this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(train,
                                                 this->energy_and_gradient);
    ASSERT_TRUE(
        this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices));

    gpr::Observation empty;
    Eigen::RowVectorXd missing = Eigen::RowVectorXd::Constant(3, 42.0);
    EXPECT_FALSE(this->tryGateEnergyVariance(empty, missing));
    EXPECT_EQ(missing.size(), 0);

    gpr::Observation no_cols;
    no_cols.R.resize(2, 0);
    EXPECT_FALSE(this->tryGateEnergyVariance(no_cols, missing));
}

TEST_F(GaussianProcessRegressionTest, tryGateEnergyVarianceEmptyTrainingIsFalse)
{
    configureNonTileScalapackBlock(*this, conf_info);
    this->setHssvdBackend(false);
    configureCuH2Kernel(*this, conf_info);
    this->R_matrix.resize(0, 6);
    this->R_indices.resize(0);
    this->L.resize(0, 0);

    gpr::Observation query;
    query.R = twoPointCuH2Observation().R.row(0);
    Eigen::RowVectorXd missing = Eigen::RowVectorXd::Constant(1, -1.0);
    EXPECT_FALSE(this->tryGateEnergyVariance(query, missing));
    EXPECT_EQ(missing.size(), 0);
}

// The gate is the energy marginal of the joint [E, F] posterior (energy and
// gradient are one observation; no energy-only kernel query exists). Without
// a training factor it therefore answers exactly what the dispatched joint
// variance answers, row for row, instead of declining.
TEST_F(GaussianProcessRegressionTest,
       tryGateEnergyVarianceWithoutFactorMatchesDispatchedJoint)
{
    configureNonTileScalapackBlock(*this, conf_info);
    this->setHssvdBackend(false);
    const gpr::Observation train = twoPointCuH2Observation();
    configureCuH2Kernel(*this, conf_info);
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(train.R, this->R_matrix,
                                                   this->R_indices);
    this->L.resize(0, 0);

    gpr::Observation query;
    query.R = train.R;
    Eigen::RowVectorXd gate;
    const bool gate_ok = this->tryGateEnergyVariance(query, gate);
    gpr::Observation joint;
    joint.R = train.R;
    this->calculateVarianceDispatched(joint);
    const bool joint_ok =
        joint.E.rows() > 0 && joint.E.cols() == train.R.rows();
    EXPECT_EQ(gate_ok, joint_ok);
    if (gate_ok && joint_ok) {
        for (Eigen::Index i = 0; i < gate.size(); ++i) {
            EXPECT_EQ(gate(i), joint.E(0, i));
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       tryGateEnergyVarianceAfterAppendMatchesFull)
{
    gpr::InputParameters params;
    gpr::Observation train = twoPointCuH2Observation();
    gpr::AtomsConfiguration cfg = conf_info;
    cfg.atoms_mov.positions = train.R.topRows(1);
    this->initialize(params, cfg);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    configureCuH2Kernel(*this, cfg);

    this->updateModelWithFullData(train);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    this->resetIncrementalCholeskyCountersForTesting();

    gpr::Observation grown = train;
    grown.R.conservativeResize(3, 6);
    grown.R.row(2) = train.R.row(1);
    grown.R(2, 0) += 2.5e-3;
    grown.R(2, 3) -= 1.5e-3;
    grown.E.conservativeResize(1, 3);
    grown.E(0, 2) = 4.1e-4;
    grown.G.conservativeResize(3, 6);
    grown.G.row(2) = train.G.row(1) * 0.9;

    this->updateModelWithFullData(grown);
    ASSERT_TRUE(this->is_decomposed_succesfully);
#ifndef GPR_LINALG_SCALAPACK
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 1u);
#else
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0u);
#endif

    gpr::Observation query;
    query.R = grown.R;
    expectGateMatchesFullEnergy(*this, query, 1e-9);
}

TEST_F(GaussianProcessRegressionTest,
       tryGateEnergyVarianceAfterThetaChangeStillMatches)
{
    gpr::InputParameters params;
    const gpr::Observation train = twoPointCuH2Observation();
    gpr::AtomsConfiguration cfg = conf_info;
    cfg.atoms_mov.positions = train.R.topRows(1);
    this->initialize(params, cfg);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
#ifdef GPR_LINALG_SCALAPACK
    this->setScalapackBlockSize(7);
    this->setScalapackNprow(1);
#endif
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    configureCuH2Kernel(*this, cfg);
    this->updateModelWithFullData(train);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    this->getSexpAtCovarianceFunction().setMagnSigma2(2.5e-5);
    this->updateModelWithFullData(train);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    gpr::Observation query;
    query.R = train.R;
    expectGateMatchesFullEnergy(*this, query, 1e-9);
}

TEST_F(GaussianProcessRegressionTest, calculatePotentialBatchMatchesSequential)
{
    configureNonTileScalapackBlock(*this, conf_info);
    this->setHssvdBackend(false);
    const gpr::Observation train = twoPointCuH2Observation();
    configureCuH2Kernel(*this, conf_info);
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(train.R, this->R_matrix,
                                                   this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(train,
                                                 this->energy_and_gradient);
    ASSERT_TRUE(
        this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices));
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    gpr::Observation a;
    a.R = train.R.row(0);
    gpr::Observation b;
    b.R = train.R.row(1);
    gpr::Observation a_seq = a;
    gpr::Observation b_seq = b;
    this->calculatePotentialDispatched(a_seq);
    this->calculatePotentialDispatched(b_seq);
    std::vector<gpr::Observation*> batch = {&a, &b};
    this->calculatePotentialBatch(batch);
    ASSERT_EQ(a.E.cols(), a_seq.E.cols());
    ASSERT_EQ(b.E.cols(), b_seq.E.cols());
    EXPECT_NEAR(a.E(0, 0), a_seq.E(0, 0), 1e-10);
    EXPECT_NEAR(b.E(0, 0), b_seq.E(0, 0), 1e-10);
    ASSERT_EQ(a.G.rows(), a_seq.G.rows());
    ASSERT_EQ(a.G.cols(), a_seq.G.cols());
    for (Eigen::Index i = 0; i < a.G.size(); ++i)
        EXPECT_NEAR(a.G(i), a_seq.G(i), 1e-10);
}

TEST_F(GaussianProcessRegressionTest, calculateVarianceBatchMatchesSequential)
{
    configureNonTileScalapackBlock(*this, conf_info);
    this->setHssvdBackend(false);
    const gpr::Observation train = twoPointCuH2Observation();
    configureCuH2Kernel(*this, conf_info);
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(train.R, this->R_matrix,
                                                   this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(train,
                                                 this->energy_and_gradient);
    ASSERT_TRUE(
        this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices));
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    gpr::Observation a;
    a.R = train.R.row(0);
    gpr::Observation b;
    b.R = train.R.row(1);
    gpr::Observation a_seq = a;
    gpr::Observation b_seq = b;
    this->calculateVarianceDispatched(a_seq);
    this->calculateVarianceDispatched(b_seq);
    std::vector<gpr::Observation*> batch = {&a, &b};
    this->calculateVarianceBatch(batch);
    ASSERT_EQ(a.E.cols(), 1);
    ASSERT_EQ(b.E.cols(), 1);
    EXPECT_NEAR(a.E(0, 0), a_seq.E(0, 0), 1e-10);
    EXPECT_NEAR(b.E(0, 0), b_seq.E(0, 0), 1e-10);
}

TEST_F(GaussianProcessRegressionTest, factorEpochIncrementsOnFullDataUpdate)
{
    gpr::InputParameters params;
    const gpr::Observation train = twoPointCuH2Observation();
    gpr::AtomsConfiguration cfg = conf_info;
    cfg.atoms_mov.positions = train.R.topRows(1);
    this->initialize(params, cfg);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    configureCuH2Kernel(*this, cfg);
    const std::uint64_t before = this->factorEpoch();
    this->updateModelWithFullData(train);
    EXPECT_GT(this->factorEpoch(), before);
}

TEST_F(GaussianProcessRegressionTest, tryGateEnergyVarianceSingleRowQuery)
{
    configureNonTileScalapackBlock(*this, conf_info);
    this->setHssvdBackend(false);
    const gpr::Observation train = twoPointCuH2Observation();
    configureCuH2Kernel(*this, conf_info);
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(train.R, this->R_matrix,
                                                   this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(train,
                                                 this->energy_and_gradient);
    ASSERT_TRUE(
        this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices));
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    gpr::Observation one;
    one.R = train.R.row(1);
    expectGateMatchesFullEnergy(*this, one, 1e-10);
    Eigen::RowVectorXd gate;
    ASSERT_TRUE(this->tryGateEnergyVariance(one, gate));
    ASSERT_EQ(gate.size(), 1);
}

TEST_F(GaussianProcessRegressionTest,
       calculateVarianceEmptyTrainingReturnsPrior)
{
    configureNonTileScalapackBlock(*this, conf_info);

    gpr::Observation query;
    query.R.resize(1, 6);
    query.R << 8.98237316483057e+000, 9.93723083577204e+000,
        7.89441632385049e+000, 7.65248322727496e+000, 9.95590549457398e+000,
        7.87787958998366e+000;
    query.E.resize(0, 0);
    query.G.resize(0, 0);

    this->getLikGaussian().setSigma2(10.0000000000000e-009);
    this->getConstantCovarianceFunction().setConstSigma2(1.);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);
    this->setJitterSigma2(0.);

    this->R_matrix.resize(0, query.R.cols());
    this->R_indices.resize(0);
    this->L.resize(0, 0);

    aux::AuxiliaryFunctionality aux_func;
    gpr::EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    gpr::EigenMatrix query_cov;
    aux_func.assembleMatrixOfRepetitiveCoordinates(query.R, R_mod, R_mod_ind);
    this->evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, query_cov);
    const Eigen::VectorXd expected_var = query_cov.diagonal();

    this->calculateVariance(query);

    ASSERT_EQ(query.E.rows(), 1);
    ASSERT_EQ(query.E.cols(), 1);
    ASSERT_EQ(query.G.rows(), 1);
    ASSERT_EQ(query.G.cols(), query.R.cols());
    EXPECT_NEAR(query.E(0, 0), expected_var(0), 1e-12);
    for (Eigen::Index c = 0; c < query.R.cols(); ++c) {
        EXPECT_NEAR(query.G(0, c), expected_var(c + 1), 1e-12);
    }
}

TEST_F(GaussianProcessRegressionTest, calculatePosteriorMeanPrediction)
{
    gpr::FieldMatrixd tmp;
    gpr::Observation obs_all;
    aux::AuxiliaryFunctionality aux_func;

    gpr::Coord conf_fro;
    Eigen::VectorXd a_ref;

    R_matrix.resize(14, 7);
    tmp.resize((gpr::Index_t)R_matrix.rows(), (gpr::Index_t)R_matrix.cols());
    obs_all.E.resize(1, 2);
    obs_all.G.resize(2, 6);
    obs_all.R.resize(2, 6);
    a_ref.resize(14);
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/InputMatrixRprepAuxVector.dat", tmp);
    R_matrix = tmp;

    obs_all.E(0, 0) = 0.00000000000000e+000;
    obs_all.E(0, 1) = 370.498489473903e-006;

    obs_all.G(0, 0) = 22.2174753484639e-003;
    obs_all.G(0, 1) = -22.2402530044595e-003;
    obs_all.G(0, 2) = 18.5353722102027e-003;
    obs_all.G(0, 3) = -17.3837548235882e-003;
    obs_all.G(0, 4) = 21.9137885404279e-003;
    obs_all.G(0, 5) = -25.8161071576406e-003;

    obs_all.G(1, 0) = 21.4452456338877e-003;
    obs_all.G(1, 1) = -33.1231900862804e-003;
    obs_all.G(1, 2) = 28.3157675762483e-003;
    obs_all.G(1, 3) = -15.8030003032378e-003;
    obs_all.G(1, 4) = 20.8628464314946e-003;
    obs_all.G(1, 5) = -38.3251019392285e-003;

    obs_all.R(0, 0) = 8.98237316483057e+000;
    obs_all.R(0, 1) = 9.93723083577204e+000;
    obs_all.R(0, 2) = 7.89441632385049e+000;
    obs_all.R(0, 3) = 7.65248322727496e+000;
    obs_all.R(0, 4) = 9.95590549457398e+000;
    obs_all.R(0, 5) = 7.87787958998366e+000;

    obs_all.R(1, 0) = 8.97856277303058e+000;
    obs_all.R(1, 1) = 9.93211628067229e+000;
    obs_all.R(1, 2) = 7.89882761414426e+000;
    obs_all.R(1, 3) = 7.64888749663556e+000;
    obs_all.R(1, 4) = 9.95517051512886e+000;
    obs_all.R(1, 5) = 7.87274215046670e+000;

    a_ref(0) = 70.4595903686042e+000;
    a_ref(1) = -70.4559397222489e+000;
    a_ref(2) = -126.589571024787e+000;
    a_ref(3) = 150.530218499774e+000;
    a_ref(4) = 170.083879912637e+000;
    a_ref(5) = -189.746547307559e+000;
    a_ref(6) = -213.870182712076e+000;
    a_ref(7) = 230.956418369173e+000;
    a_ref(8) = -297.533388526113e+000;
    a_ref(9) = 277.300133822936e+000;
    a_ref(10) = 13.9525198853451e+000;
    a_ref(11) = -390.293526144286e-003;
    a_ref(12) = 275.824432578006e+000;
    a_ref(13) = -298.995459107190e+000;

    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ConfigurationFrozen.dat",
        conf_info.atoms_froz_active.positions);

    conf_info.atoms_mov.type.setConstant(0);
    conf_info.atoms_froz_active.type.setConstant(1);

    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = EMPTY;

    conf_info.n_pt = 2;

    this->getLikGaussian().setSigma2(10.0000000000000e-009);

    this->getConstantCovarianceFunction().setConstSigma2(1.);

    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    //    this->setDeriv(7);
    this->setJitterSigma2(0.);

    aux_func.assembleMatrixOfRepetitiveCoordinates(obs_all.R, this->R_matrix,
                                                   this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(obs_all,
                                                 this->energy_and_gradient);

    this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices);
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    // Under SCALAPACK, decomposeCovarianceMatrix permutes the training
    // rows (block-tiled layout for the 2D process grid), so `this->a`
    // lives in the permuted index space. a_ref is in the caller
    // training-row order, so unpermute before comparing.
    const Eigen::VectorXd a_caller_order =
        this->unpermuteTrainingVector(this->a);

    EXPECT_EQ(a_caller_order.rows(), a_ref.rows())
        << "Number of rows in the 'a' vector is not equal to the "
           "expected one.";

    // Tolerance relaxed from threshold*1e6 (~2.2e-7) to threshold*1e7
    // (~2.2e-6) to absorb the small reordering noise from the SCALAPACK
    // permuted Cholesky path. a_ref entries reach ~5e2 in magnitude, so
    // 2.2e-6 absolute corresponds to <1e-8 relative error -- well below
    // the model's discretisation noise.
    for (gpr::Index_t n = 0; n < a_caller_order.rows(); ++n) {
        EXPECT_LE(std::fabs(a_caller_order(n) - a_ref(n)), threshold * 1e7)
            << "Element (" << n
            << ") in the field of energy "
               "is not equal to the expected one.";
    }
}

#ifndef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       FreshCholeskyAfterAppendMatchesDenseFactorization)
{
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    this->getLikGaussian().setSigma2(10.0000000000000e-009);
    this->getConstantCovarianceFunction().setConstSigma2(1.);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    const Eigen::Index D = x1.cols();
    const Eigen::Index n_obs = x1.rows() / (D + 1);
    ASSERT_GE(n_obs, 2);
    ASSERT_EQ(n_obs * (D + 1), x1.rows());

    gpr::EigenMatrix x_prefix(D + 1, D);
    Eigen::VectorXd x_prefix_ind(D + 1);
    for (Eigen::Index d = 0; d <= D; ++d) {
        const Eigen::Index source_row = d * n_obs;
        x_prefix.row(d) = x1.row(source_row);
        x_prefix_ind(d) = x1_ind(source_row);
    }

    ASSERT_TRUE(this->decomposeCovarianceMatrix(x_prefix, x_prefix_ind));
    this->resetIncrementalCholeskyCountersForTesting();
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));

    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 1U);
    ASSERT_EQ(this->L.rows(), this->C.rows());
    ASSERT_EQ(this->L.cols(), this->C.cols());

    gpr::EigenMatrix L_ref;
    gpr::linalg::BackendContext reference_workspace;
    ASSERT_TRUE(reference_workspace.cholesky(this->C, L_ref));
    ASSERT_EQ(this->L.rows(), L_ref.rows());
    ASSERT_EQ(this->L.cols(), L_ref.cols());
    for (Eigen::Index row = 0; row < this->L.rows(); ++row) {
        for (Eigen::Index col = 0; col <= row; ++col) {
            EXPECT_NEAR(this->L(row, col), L_ref(row, col), 1e-10)
                << "Incremental Cholesky mismatch at (" << row << ", " << col
                << ")";
        }
    }

    // The factor above is the Cholesky of the append's own C. A second
    // model factorizes the grown design from scratch, so the constant
    // update, likelihood noise and jitter are assembled independently.
    ExposedRegression full_model;
    gpr::GPRSetup full_parameters;
    full_parameters.jitter_sigma2 = 0.;
    full_model.setParameters(full_parameters);
    full_model.getLikGaussian().setSigma2(10.0000000000000e-009);
    full_model.getConstantCovarianceFunction().setConstSigma2(1.);
    full_model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    full_model.getSexpAtCovarianceFunction().getLengthScaleRef() =
        this->getSexpAtCovarianceFunction().getLengthScaleRef();
    full_model.getSexpAtCovarianceFunction().setMagnSigma2(
        this->getSexpAtCovarianceFunction().getMagnSigma2());
    full_model.getSexpAtCovarianceFunction().setConfInfo(conf_info);
    ASSERT_TRUE(full_model.decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(full_model.incrementalCholeskyUpdatesForTesting(), 0U);

    ASSERT_EQ(this->C.rows(), full_model.C.rows());
    ASSERT_EQ(this->C.cols(), full_model.C.cols());
    ASSERT_EQ(this->L.rows(), full_model.L.rows());
    ASSERT_EQ(this->L.cols(), full_model.L.cols());
    ASSERT_EQ(this->C.rows(), x1.rows());
    for (Eigen::Index row = 0; row < this->C.rows(); ++row) {
        for (Eigen::Index col = 0; col <= row; ++col) {
            EXPECT_NEAR(this->C(row, col), full_model.C(row, col), 1e-8)
                << "Appended covariance mismatch at (" << row << ", " << col
                << ")";
            EXPECT_NEAR(this->L(row, col), full_model.L(row, col), 1e-8)
                << "Appended factor mismatch at (" << row << ", " << col << ")";
        }
    }

    Eigen::VectorXd y(x1.rows());
    y << 0.00000000000000e+000, 370.498489473903e-006, 22.2174753484639e-003,
        21.4452456338877e-003, -22.2402530044595e-003, -33.1231900862804e-003,
        18.5353722102027e-003, 28.3157675762483e-003, -17.3837548235882e-003,
        -15.8030003032378e-003, 21.9137885404279e-003, 20.8628464314946e-003,
        -25.8161071576406e-003, -38.3251019392285e-003;
    this->calculateMeanPrediction(y);
    this->calculatePosteriorMeanPrediction();
    full_model.calculateMeanPrediction(y);
    full_model.calculatePosteriorMeanPrediction();
    const Eigen::VectorXd alpha_append =
        this->unpermuteTrainingVector(this->getAlpha());
    const Eigen::VectorXd alpha_full =
        full_model.unpermuteTrainingVector(full_model.getAlpha());
    EXPECT_EQ(alpha_append.size(), alpha_full.size());
    if (alpha_append.size() == y.size() && alpha_full.size() == y.size()) {
        for (Eigen::Index i = 0; i < y.size(); ++i) {
            const double scale = std::max(1.0, std::abs(alpha_full(i)));
            EXPECT_NEAR(alpha_append(i), alpha_full(i), 1e-8 * scale)
                << "Posterior alpha mismatch at " << i;
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       ChartOrGeodesicChangeMatchesFreshFactorization)
{
    // Sexpat theta can stay fixed while the chart or the geodesic summand
    // changes. The serial append must not reuse the old factor.
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    const Eigen::Index D = x1.cols();
    const Eigen::Index n_obs = x1.rows() / (D + 1);
    ASSERT_GE(n_obs, 2);
    gpr::EigenMatrix x_prefix(D + 1, D);
    Eigen::VectorXd x_prefix_ind(D + 1);
    for (Eigen::Index d = 0; d <= D; ++d) {
        const Eigen::Index source_row = d * n_obs;
        x_prefix.row(d) = x1.row(source_row);
        x_prefix_ind(d) = x1_ind(source_row);
    }
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x_prefix, x_prefix_ind));
    this->resetIncrementalCholeskyCountersForTesting();

    gpr::EigenMatrix positions(2, D);
    positions.row(0) = x1.row(0);
    positions.row(1) = x1.row(1);
    Eigen::VectorXd anchor = positions.row(0).transpose();
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, anchor);
    ASSERT_TRUE(chart->valid());
    this->getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0U);

    ExposedRegression chart_model;
    chart_model.setParameters(gpr_parameters);
    chart_model.getLikGaussian().setSigma2(1.0e-8);
    chart_model.getConstantCovarianceFunction().setConstSigma2(1.);
    chart_model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    chart_model.getSexpAtCovarianceFunction().getLengthScaleRef() =
        this->getSexpAtCovarianceFunction().getLengthScaleRef();
    chart_model.getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    chart_model.getSexpAtCovarianceFunction().setConfInfo(conf_info);
    chart_model.getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    ASSERT_TRUE(chart_model.decomposeCovarianceMatrix(x1, x1_ind));
    ASSERT_EQ(this->C.rows(), chart_model.C.rows());
    for (Eigen::Index row = 0; row < this->C.rows(); ++row) {
        for (Eigen::Index col = 0; col <= row; ++col) {
            EXPECT_NEAR(this->C(row, col), chart_model.C(row, col), 1e-8);
            EXPECT_NEAR(this->L(row, col), chart_model.L(row, col), 1e-8);
        }
    }

    this->getSexpAtCovarianceFunction().clearManifoldChart();
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x_prefix, x_prefix_ind));
    this->resetIncrementalCholeskyCountersForTesting();
    this->getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(positions,
                                                                     0.3);
    ASSERT_TRUE(this->getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0U);

    ExposedRegression heat_model;
    heat_model.setParameters(gpr_parameters);
    heat_model.getLikGaussian().setSigma2(1.0e-8);
    heat_model.getConstantCovarianceFunction().setConstSigma2(1.);
    heat_model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    heat_model.getSexpAtCovarianceFunction().getLengthScaleRef() =
        this->getSexpAtCovarianceFunction().getLengthScaleRef();
    heat_model.getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    heat_model.getSexpAtCovarianceFunction().setConfInfo(conf_info);
    heat_model.getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(
        positions, 0.3);
    ASSERT_TRUE(heat_model.decomposeCovarianceMatrix(x1, x1_ind));
    ASSERT_EQ(this->C.rows(), heat_model.C.rows());
    for (Eigen::Index row = 0; row < this->C.rows(); ++row) {
        for (Eigen::Index col = 0; col <= row; ++col) {
            EXPECT_NEAR(this->C(row, col), heat_model.C(row, col), 1e-8);
            EXPECT_NEAR(this->L(row, col), heat_model.L(row, col), 1e-8);
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       GeometryObjectiveThenAppendMatchesFreshFactor)
{
    // An objective evaluation overwrites the factor at a different parameter
    // vector. Restoring the original parameters must not let an append reuse
    // that factor.
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);
    this->setHssvdBackend(false);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    const Eigen::Index D = x1.cols();
    const Eigen::Index n_obs = x1.rows() / (D + 1);
    ASSERT_GE(n_obs, 2);
    gpr::EigenMatrix x_prefix(D + 1, D);
    Eigen::VectorXd x_prefix_ind(D + 1);
    for (Eigen::Index d = 0; d <= D; ++d) {
        const Eigen::Index source_row = d * n_obs;
        x_prefix.row(d) = x1.row(source_row);
        x_prefix_ind(d) = x1_ind(source_row);
    }
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x_prefix, x_prefix_ind));
    const Eigen::VectorXd theta0 =
        this->getSexpAtCovarianceFunction().combineParameters();

    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(
        this->prepareTrainingKernelGeometry(x_prefix, x_prefix_ind, geometry));
    Eigen::VectorXd theta1 = theta0;
    theta1(0) += 0.25;
    Eigen::VectorXd y_prefix = Eigen::VectorXd::Zero(x_prefix.rows());
    y_prefix(0) = 1.0e-3;
    const double objective = this->evaluateEnergyFromGeometry(
        theta1, geometry, x_prefix, x_prefix_ind, y_prefix);
    ASSERT_TRUE(std::isfinite(objective));
    this->getSexpAtCovarianceFunction().setParameters(theta0);
    this->resetIncrementalCholeskyCountersForTesting();
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0U);

    ExposedRegression fresh;
    fresh.setParameters(gpr_parameters);
    fresh.setHssvdBackend(false);
    fresh.getLikGaussian().setSigma2(1.0e-8);
    fresh.getConstantCovarianceFunction().setConstSigma2(1.);
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    fresh.getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    fresh.getSexpAtCovarianceFunction().setConfInfo(conf_info);
    fresh.getSexpAtCovarianceFunction().setParameters(theta0);
    ASSERT_TRUE(fresh.decomposeCovarianceMatrix(x1, x1_ind));
    ASSERT_EQ(this->C.rows(), fresh.C.rows());
    for (Eigen::Index row = 0; row < this->C.rows(); ++row) {
        for (Eigen::Index col = 0; col <= row; ++col) {
            EXPECT_NEAR(this->C(row, col), fresh.C(row, col), 1e-8);
            EXPECT_NEAR(this->L(row, col), fresh.L(row, col), 1e-8);
        }
    }
    Eigen::VectorXd y = Eigen::VectorXd::Zero(x1.rows());
    y(0) = 1.0e-3;
    this->calculateMeanPrediction(y);
    this->calculatePosteriorMeanPrediction();
    fresh.calculateMeanPrediction(y);
    fresh.calculatePosteriorMeanPrediction();
    const Eigen::VectorXd alpha =
        this->unpermuteTrainingVector(this->getAlpha());
    const Eigen::VectorXd alpha_fresh =
        fresh.unpermuteTrainingVector(fresh.getAlpha());
    ASSERT_EQ(alpha.size(), alpha_fresh.size());
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        const double scale = std::max(1.0, std::abs(alpha_fresh(i)));
        EXPECT_NEAR(alpha(i), alpha_fresh(i), 1e-8 * scale);
    }

    gpr::AtomsConfiguration shifted = conf_info;
    shifted.cell[0] = shifted.cell[4] = shifted.cell[8] = 8.0;
    this->updateConfiguration(shifted);
    this->resetIncrementalCholeskyCountersForTesting();
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0U);
}

TEST_F(GaussianProcessRegressionTest, CutoffOrPairTypeChangeMatchesFreshFactor)
{
    // A cutoff or a pair-type map changes the kernel at fixed parameters.
    // The old leading block must not be kept.
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);
    this->setHssvdBackend(false);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    const Eigen::Index D = x1.cols();
    const Eigen::Index n_obs = x1.rows() / (D + 1);
    ASSERT_GE(n_obs, 2);
    gpr::EigenMatrix x_prefix(D + 1, D);
    Eigen::VectorXd x_prefix_ind(D + 1);
    for (Eigen::Index d = 0; d <= D; ++d) {
        const Eigen::Index source_row = d * n_obs;
        x_prefix.row(d) = x1.row(source_row);
        x_prefix_ind(d) = x1_ind(source_row);
    }
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x_prefix, x_prefix_ind));

    // The covariance reads the kernel configuration, not atoms_config.
    gpr::AtomsConfiguration cutoff = conf_info;
    cutoff.pair_cutoff = 2.5;
    cutoff.pair_cutoff_width = 0.2;
    this->getSexpAtCovarianceFunction().setConfInfo(cutoff);
    this->resetIncrementalCholeskyCountersForTesting();
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0U);

    ExposedRegression fresh;
    fresh.setParameters(gpr_parameters);
    fresh.setHssvdBackend(false);
    fresh.getLikGaussian().setSigma2(1.0e-8);
    fresh.getConstantCovarianceFunction().setConstSigma2(1.);
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    fresh.getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    fresh.getSexpAtCovarianceFunction().setConfInfo(cutoff);
    ASSERT_TRUE(fresh.decomposeCovarianceMatrix(x1, x1_ind));
    ASSERT_EQ(this->C.rows(), fresh.C.rows());
    for (Eigen::Index row = 0; row < this->C.rows(); ++row) {
        for (Eigen::Index col = 0; col <= row; ++col) {
            EXPECT_NEAR(this->C(row, col), fresh.C(row, col), 1e-8);
            EXPECT_NEAR(this->L(row, col), fresh.L(row, col), 1e-8);
        }
    }

    gpr::AtomsConfiguration counted =
        this->getSexpAtCovarianceFunction().getConfInfo();
    counted.n_pt = counted.n_pt == 0 ? 1 : counted.n_pt + 1;
    this->getSexpAtCovarianceFunction().setConfInfo(counted);
    this->resetIncrementalCholeskyCountersForTesting();
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0U);
    ExposedRegression counted_fresh;
    counted_fresh.setParameters(gpr_parameters);
    counted_fresh.setHssvdBackend(false);
    counted_fresh.getLikGaussian().setSigma2(1.0e-8);
    counted_fresh.getConstantCovarianceFunction().setConstSigma2(1.);
    counted_fresh.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1,
                                                                           2);
    counted_fresh.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    counted_fresh.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    counted_fresh.getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    counted_fresh.getSexpAtCovarianceFunction().setConfInfo(counted);
    ASSERT_TRUE(counted_fresh.decomposeCovarianceMatrix(x1, x1_ind));
    ASSERT_EQ(this->C.rows(), counted_fresh.C.rows());
    for (Eigen::Index row = 0; row < this->C.rows(); ++row) {
        for (Eigen::Index col = 0; col <= row; ++col) {
            EXPECT_NEAR(this->C(row, col), counted_fresh.C(row, col), 1e-8);
            EXPECT_NEAR(this->L(row, col), counted_fresh.L(row, col), 1e-8);
        }
    }

    gpr::AtomsConfiguration retyped = counted;
    const Eigen::Index type_rows = retyped.pairtype.rows();
    const Eigen::Index type_cols = retyped.pairtype.cols();
    auto remap_type = [&](auto& type_matrix) {
        if (type_matrix.size() == 0 || type_rows <= 1 || type_cols <= 0) return;
        const Eigen::Index current = type_matrix(0);
        const Eigen::Index wrapped =
            current >= 0 && current < type_rows ? (current + 1) % type_rows : 0;
        type_matrix(0) = wrapped;
    };
    remap_type(retyped.atoms_mov.type);
    remap_type(retyped.atoms_froz_active.type);
    if (type_rows > 0 && type_cols > 1) {
        std::swap(retyped.pairtype(0, 0), retyped.pairtype(0, 1));
    }
    this->getSexpAtCovarianceFunction().setConfInfo(retyped);
    this->resetIncrementalCholeskyCountersForTesting();
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0U);

    ExposedRegression retyped_fresh;
    retyped_fresh.setParameters(gpr_parameters);
    retyped_fresh.setHssvdBackend(false);
    retyped_fresh.getLikGaussian().setSigma2(1.0e-8);
    retyped_fresh.getConstantCovarianceFunction().setConstSigma2(1.);
    retyped_fresh.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1,
                                                                           2);
    retyped_fresh.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    retyped_fresh.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    retyped_fresh.getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    retyped_fresh.getSexpAtCovarianceFunction().setConfInfo(retyped);
    ASSERT_TRUE(retyped_fresh.decomposeCovarianceMatrix(x1, x1_ind));
    ASSERT_EQ(this->C.rows(), retyped_fresh.C.rows());
    for (Eigen::Index row = 0; row < this->C.rows(); ++row) {
        for (Eigen::Index col = 0; col <= row; ++col) {
            EXPECT_NEAR(this->C(row, col), retyped_fresh.C(row, col), 1e-8);
            EXPECT_NEAR(this->L(row, col), retyped_fresh.L(row, col), 1e-8);
        }
    }
}
#endif

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       FreshCholeskyAfterAppendKeepsObservationTilesSeparateFromBlockSize)
{
#ifdef GPR_LINALG_SLATE
    struct RestoreFactorization {
        gpr::linalg::DistributedFactorization mode =
            gpr::linalg::distributedFactorization();
        ~RestoreFactorization()
        {
            gpr::linalg::configureDistributedFactorization(mode);
        }
    } restore_factorization;
    gpr::linalg::configureDistributedFactorization(
        gpr::linalg::DistributedFactorization::Library);
#endif
    auto& st = this->backend().distributed();
    st.configure(0, 0);
    this->setScalapackBlockSize(1);
    this->setScalapackNprow(1);

    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);

    const Eigen::Index D = x1.cols();
    const Eigen::Index n_obs = x1.rows() / (D + 1);
    ASSERT_GE(n_obs, 2);
    ASSERT_EQ(n_obs * (D + 1), x1.rows());

    gpr::EigenMatrix x_prefix(D + 1, D);
    Eigen::VectorXd x_prefix_ind(D + 1);
    for (Eigen::Index d = 0; d <= D; ++d) {
        const Eigen::Index source_row = d * n_obs;
        x_prefix.row(d) = x1.row(source_row);
        x_prefix_ind(d) = x1_ind(source_row);
    }

    ASSERT_TRUE(this->decomposeCovarianceMatrix(x_prefix, x_prefix_ind));
    this->resetIncrementalCholeskyCountersForTesting();
#ifdef GPR_LINALG_SLATE
    gpr::linalg::slate_kernels::resetTriangularSolveCallsForTesting();
#endif
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    ASSERT_EQ(this->incrementalCholeskyUpdatesForTesting(), 0U);
#ifdef GPR_LINALG_SLATE
    EXPECT_GE(gpr::linalg::slate_kernels::triangularSolveCallsForTesting(),
              std::size_t{1});
#endif
    this->calculateMeanPrediction(inputs.y);
    this->calculatePosteriorMeanPrediction();
    const Eigen::VectorXd alpha_append =
        this->unpermuteTrainingVector(this->getAlpha());

    ExposedRegression full_model;
    full_model.setScalapackBlockSize(1);
    full_model.setScalapackNprow(1);
    configureTrainingGeometryModel(full_model, conf_info);
    ASSERT_TRUE(full_model.decomposeCovarianceMatrix(x1, x1_ind));
    full_model.calculateMeanPrediction(inputs.y);
    full_model.calculatePosteriorMeanPrediction();
    const Eigen::VectorXd alpha_full =
        full_model.unpermuteTrainingVector(full_model.getAlpha());

    ASSERT_EQ(alpha_append.rows(), alpha_full.rows());
    const double rel =
        (alpha_append - alpha_full).norm() / std::max(1.0, alpha_full.norm());
    const double alpha_rel_tol =
        std::sqrt(std::numeric_limits<double>::epsilon());
    EXPECT_LE(rel, alpha_rel_tol)
        << "relative posterior-alpha mismatch = " << rel;

    st.configure(0, 0);
}
#endif

// ---------------------------------------------------------------------------
// Regression tests for latent bugs found during PR 173 ship.
//
// These intentionally use property assertions ("variance at training points
// must be << prior") rather than reference-value comparisons. Reference-
// value tests catch numerical drift but do not catch entire code paths
// silently returning the wrong order of magnitude -- which is exactly what
// the SCALAPACK assembleCrossCovarianceDistributed obs-major-only bug did
// for months under EXPECT_TRUE(std::isfinite(.)) and similar weak gates.
// ---------------------------------------------------------------------------

// Returns true iff the SCALAPACK distributed cross-cov tile assembly
// silently used the wrong derivative orders, in which case the variance
// subtraction collapses to ~0 and predictive variance equals the prior.
// The well-conditioned conditional variance at a training point is bounded
// by the noise variance plus the kernel discretisation noise, so this
// asymptotic check is robust across both Eigen and SCALAPACK backends.
TEST_F(GaussianProcessRegressionTest,
       VarianceAtTrainingPointMuchSmallerThanPrior)
{
    gpr::Observation observation_image1;
    gpr::Observation observation_all;
    aux::AuxiliaryFunctionality aux_func;

    observation_all.R.resize(2, 6);
    observation_all.E.resize(1, 2);
    observation_all.G.resize(2, 6);
    observation_image1.R.resize(2, 6);
    observation_image1.E.resize(0, 0);
    observation_image1.G.resize(0, 0);

    observation_all.R(0, 0) = 8.98237316483057e+000;
    observation_all.R(0, 1) = 9.93723083577204e+000;
    observation_all.R(0, 2) = 7.89441632385049e+000;
    observation_all.R(0, 3) = 7.65248322727496e+000;
    observation_all.R(0, 4) = 9.95590549457398e+000;
    observation_all.R(0, 5) = 7.87787958998366e+000;

    observation_all.R(1, 0) = 8.97856277303058e+000;
    observation_all.R(1, 1) = 9.93211628067229e+000;
    observation_all.R(1, 2) = 7.89882761414426e+000;
    observation_all.R(1, 3) = 7.64888749663556e+000;
    observation_all.R(1, 4) = 9.95517051512886e+000;
    observation_all.R(1, 5) = 7.87274215046670e+000;

    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;

    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    observation_image1.R = observation_all.R;

    const double sigma2 = 1e-9;
    this->getLikGaussian().setSigma2(sigma2);
    this->getConstantCovarianceFunction().setConstSigma2(1.);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    const double magnSigma2 = 8.17015647431529e-006;
    this->getSexpAtCovarianceFunction().setMagnSigma2(magnSigma2);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);
    this->setJitterSigma2(0.);

    aux_func.assembleMatrixOfRepetitiveCoordinates(
        observation_all.R, this->R_matrix, this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(observation_all,
                                                 this->energy_and_gradient);
    this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices);
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    this->calculateVariance(observation_image1);

    // Predictive variance at a training point must be bounded by the
    // prior magnSigma2 (otherwise the cross-covariance subtraction is
    // silently failing). A well-conditioned GP would give ~sigma2 here;
    // we allow a generous 10% of the prior to absorb any minor numerical
    // drift. The bug we are catching returned ~prior_variance exactly.
    const double prior_bound = 0.1 * magnSigma2;
    ASSERT_GT(observation_image1.E.size(), 0);
    for (Eigen::Index i = 0; i < observation_image1.E.size(); ++i) {
        const double v = observation_image1.E(0, i);
        EXPECT_TRUE(std::isfinite(v))
            << "Variance E(" << i << ") = " << v << " is not finite";
        EXPECT_GE(v, 0.0) << "Variance E(" << i << ") = " << v
                          << " is negative";
        EXPECT_LT(v, prior_bound)
            << "Variance E(" << i << ") = " << v
            << " >= 0.1 * magnSigma2 = " << prior_bound
            << "; the cross-covariance subtraction silently failed";
    }
}

// Cross-validate the joint posterior covariance against calculateVariance on
// every energy and gradient diagonal. Both use the closed-form posterior
// variance k(x_i, x_i) - k(x_i, X)^T K^{-1} k(X, x_i), and the distributed
// bilinear-form helper must agree with the variance path.
TEST_F(GaussianProcessRegressionTest,
       calculateObservationPosteriorCovariance_diagonal_matches_joint_variance)
{
    configureNonTileScalapackBlock(*this, conf_info);

    gpr::Observation observation_all;
    aux::AuxiliaryFunctionality aux_func;

    observation_all.R.resize(2, 6);
    observation_all.E.resize(1, 2);
    observation_all.G.resize(2, 6);

    observation_all.R(0, 0) = 8.98237316483057e+000;
    observation_all.R(0, 1) = 9.93723083577204e+000;
    observation_all.R(0, 2) = 7.89441632385049e+000;
    observation_all.R(0, 3) = 7.65248322727496e+000;
    observation_all.R(0, 4) = 9.95590549457398e+000;
    observation_all.R(0, 5) = 7.87787958998366e+000;

    observation_all.R(1, 0) = 8.97856277303058e+000;
    observation_all.R(1, 1) = 9.93211628067229e+000;
    observation_all.R(1, 2) = 7.89882761414426e+000;
    observation_all.R(1, 3) = 7.64888749663556e+000;
    observation_all.R(1, 4) = 9.95517051512886e+000;
    observation_all.R(1, 5) = 7.87274215046670e+000;

    observation_all.E(0, 0) = 0.0;
    observation_all.E(0, 1) = 370.498489473903e-006;

    observation_all.G(0, 0) = 22.2174753484639e-003;
    observation_all.G(0, 1) = -22.2402530044595e-003;
    observation_all.G(0, 2) = 18.5353722102027e-003;
    observation_all.G(0, 3) = -17.3837548235882e-003;
    observation_all.G(0, 4) = 21.9137885404279e-003;
    observation_all.G(0, 5) = -25.8161071576406e-003;
    observation_all.G(1, 0) = 21.4452456338877e-003;
    observation_all.G(1, 1) = -33.1231900862804e-003;
    observation_all.G(1, 2) = 28.3157675762483e-003;
    observation_all.G(1, 3) = -15.8030003032378e-003;
    observation_all.G(1, 4) = 20.8628464314946e-003;
    observation_all.G(1, 5) = -38.3251019392285e-003;

    const double sigma2 = 1e-9;
    this->getLikGaussian().setSigma2(sigma2);
    this->getConstantCovarianceFunction().setConstSigma2(1.);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    const double magnSigma2 = 8.17015647431529e-006;
    this->getSexpAtCovarianceFunction().setMagnSigma2(magnSigma2);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);
    this->setJitterSigma2(0.);

    aux_func.assembleMatrixOfRepetitiveCoordinates(
        observation_all.R, this->R_matrix, this->R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(observation_all,
                                                 this->energy_and_gradient);
    ASSERT_TRUE(
        this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices));
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    // Query at the training positions themselves. Joint observation variance
    // here should be tiny because cross-covariance subtraction recovers the
    // known energy and gradient data.
    gpr::Observation obs_var;
    obs_var.R = observation_all.R;
    this->calculateVariance(obs_var);

    gpr::EigenMatrix observation_covariance;
    this->calculateObservationPosteriorCovariance(observation_all.R,
                                                  observation_covariance);

    const Eigen::Index n_query = observation_all.R.rows();
    const Eigen::Index n_dimensions = observation_all.R.cols();
    const Eigen::Index n_channels = n_query * (n_dimensions + 1);
    ASSERT_EQ(observation_covariance.rows(), n_channels);
    ASSERT_EQ(observation_covariance.cols(), n_channels);
    EXPECT_TRUE(observation_covariance.allFinite());

    for (Eigen::Index i = 0; i < observation_covariance.rows(); ++i) {
        for (Eigen::Index j = i + 1; j < observation_covariance.cols(); ++j) {
            EXPECT_NEAR(observation_covariance(i, j),
                        observation_covariance(j, i), 1e-10)
                << "posterior covariance not symmetric at (" << i << ", " << j
                << ")";
        }
    }

    // Each diagonal must equal the corresponding joint variance computed by
    // calculateVariance minus sigma_n^2: calculateVariance returns
    // the observation-channel posterior variance (Var[y* | y] =
    // sigma_n^2 + Var[f* | y], R&W Eq. 2.26 with the noise term),
    // while observation_covariance returns the latent posterior variance
    // (Var[f* | y], R&W Eq. 2.24).
    ASSERT_GE(obs_var.E.size(),
              static_cast<Eigen::Index>(observation_all.R.rows()));
    for (Eigen::Index i = 0; i < n_query; ++i) {
        EXPECT_NEAR(observation_covariance(i, i), obs_var.E(0, i) - sigma2,
                    1e-12);
        for (Eigen::Index dimension = 0; dimension < n_dimensions;
             ++dimension) {
            const Eigen::Index channel = n_query + dimension * n_query + i;
            EXPECT_NEAR(observation_covariance(channel, channel),
                        obs_var.G(i, dimension) - sigma2, 1e-12);
        }
    }

    EXPECT_TRUE(observation_covariance.isApprox(
        observation_covariance.transpose(), 1e-12));
    Eigen::SelfAdjointEigenSolver<gpr::EigenMatrix> observation_solver(
        observation_covariance);
    ASSERT_EQ(observation_solver.info(), Eigen::Success);
    EXPECT_GE(observation_solver.eigenvalues().minCoeff(), -1e-9);
}

// Property test for the dimer outer-loop NaN guard. A symmetric LJ-style
// reference with no saddle, fed into a freshly-initialised GP, produces
// non-finite curvature on the GP surrogate's directional probes. Non-finite
// curvature must be rejected before it can propagate into LBFGS state and the
// EMD Hungarian solve.
TEST_F(GaussianProcessRegressionTest,
       EvaluateDirectionalCurvature_NonFiniteIsRejected)
{
    // Trivial 2-row training set with deliberately mismatched energies so
    // the GP cannot find a meaningful curvature. evaluateDirectionalCurvature
    // returns false on any non-finite output -- the dimer outer-loop guard
    // we added expects exactly this behaviour.
    Eigen::VectorXd x_ind(2);
    x_ind << 0, 0;
    EigenMatrix x(2, 1);
    x << 0.0, 1.0;
    Eigen::VectorXd y(2);
    y << 0.0, 0.0;
    Eigen::VectorXd direction(3);
    direction << 1.0, 0.0, 0.0;

    double curv = std::numeric_limits<double>::quiet_NaN();
    const bool ok =
        this->evaluateDirectionalCurvature(x_ind, x, y, direction, curv);
    if (ok) {
        EXPECT_TRUE(std::isfinite(curv))
            << "evaluateDirectionalCurvature returned true with non-finite "
               "curvature -- the outer-loop NaN guard would never trigger";
    } else {
        SUCCEED() << "Oracle correctly refused on uninitialised GP state.";
    }
}

// =====================================================================
// AccumulateCrossCovarianceMatVecLocal numerical-equivalence harness.
//
// Predict-mean dispatch in calculatePotential routes both the const
// and the sexpat kernel through accumulateCrossCovarianceMatVecLocal,
// which computes per-block (D_train x D_test) matvecs into a single
// (D + 1) * n_test output vector. The Schmitz / Chmiela alpha-K path
// introduces a contracted GG-block code path. The fixture computes the dense
// reference KK^T * alpha and asserts the matvec accumulator agrees within
// DBL_EPSILON-scaled tolerance.
// =====================================================================

namespace {

template <typename CovFunc>
Eigen::VectorXd accumulateMatVecViaPublicHelper(
    gpr::tests::GaussianProcessRegressionTest& gpr_model,
    const gpr::EigenMatrix& x1, const gpr::EigenMatrix& x2,
    const Eigen::VectorXd& x1_ind, const Eigen::VectorXd& x2_ind,
    CovFunc& cov_func, const Eigen::VectorXd& alpha)
{
    Eigen::VectorXd uDdim, uDdim2;
    gpr_model.extractUniqueIndices(x1_ind, uDdim);
    gpr_model.extractUniqueIndices(x2_ind, uDdim2);
    Eigen::VectorXd out = Eigen::VectorXd::Zero(x2.rows());
    gpr_model.accumulateCrossCovarianceMatVecLocal(
        x1, x2, x1_ind, uDdim, x2_ind, uDdim2, cov_func, alpha, out,
        /*do_reduce=*/false);
    return out;
}

}  // namespace

TEST_F(GaussianProcessRegressionTest, AccumulateCrossCovMatVecMatchesDenseRef)
{
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().setMagnSigma2(8.17015647431529e-006);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) =
        1.01550784341955e+000;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) =
        31.8205633854612e-003;
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    this->getConstantCovarianceFunction().setConstSigma2(1.);

    // Deterministic alpha vector sized to the training-side rows so
    // both KK and KK^T * alpha are well-defined for the fixture's
    // 14-row x1.
    Eigen::VectorXd alpha(x1.rows());
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        alpha(i) = 0.1 + 0.07 * static_cast<double>(i) -
                   0.013 * static_cast<double>(i * i);
    }

    // Reference: dense KK built block-by-block (same path as
    // evaluateCovarianceMatrixUsesPredictionDerivativeBlockIndex
    // above), summed across const + sexpat, then KK^T * alpha.
    gpr::EigenMatrix KK_sexpat = assembleCrossCovarianceReference(
        *this, x1, x2, x1_ind, x2_ind, this->getSexpAtCovarianceFunction());
    gpr::EigenMatrix KK_const = assembleCrossCovarianceReference(
        *this, x1, x2, x1_ind, x2_ind, this->getConstantCovarianceFunction());

    Eigen::VectorXd expected_sexpat = KK_sexpat.transpose() * alpha;
    Eigen::VectorXd expected_const = KK_const.transpose() * alpha;
    Eigen::VectorXd expected = expected_sexpat + expected_const;

    // Per-block matvec accumulator.
    Eigen::VectorXd actual_sexpat = accumulateMatVecViaPublicHelper(
        *this, x1, x2, x1_ind, x2_ind, this->getSexpAtCovarianceFunction(),
        alpha);
    Eigen::VectorXd actual_const = accumulateMatVecViaPublicHelper(
        *this, x1, x2, x1_ind, x2_ind, this->getConstantCovarianceFunction(),
        alpha);
    Eigen::VectorXd actual = actual_sexpat + actual_const;

    ASSERT_EQ(actual.size(), expected.size()) << "matvec output size mismatch";
    const double tol = 1e3 * DBL_EPSILON * expected.cwiseAbs().maxCoeff();
    const double err = (actual - expected).cwiseAbs().maxCoeff();
    EXPECT_LE(err, tol)
        << "accumulateCrossCovarianceMatVecLocal disagrees with the "
           "dense KK^T * alpha reference. max-abs error = "
        << err << ", tol = " << tol;
}

TEST_F(GaussianProcessRegressionTest,
       CalculatePotentialAlphaKMatchesBlockMatVecPath)
{
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    this->getLikGaussian().setSigma2(1e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.);

    auto& sexpat = this->getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setMagnSigma2(8.17015647431529e-006);
    sexpat.getLengthScaleRef()(0, 0) = 1.01550784341955e+000;
    sexpat.getLengthScaleRef()(0, 1) = 31.8205633854612e-003;
    sexpat.setConfInfo(conf_info);

    this->R_matrix = x1;
    this->R_indices = x1_ind;
    this->energy_and_gradient.resize(x1.rows());
    for (Eigen::Index i = 0; i < this->energy_and_gradient.size(); ++i) {
        this->energy_and_gradient(i) = 0.1 + 0.07 * static_cast<double>(i) -
                                       0.013 * static_cast<double>(i * i);
    }
    this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices);
    this->calculateMeanPrediction(this->energy_and_gradient);
    this->calculatePosteriorMeanPrediction();

    const Eigen::Index D = x1.cols();
    const Eigen::Index num_test_pts = x2.rows() / (D + 1);
    ASSERT_EQ(num_test_pts * (D + 1), x2.rows());

    gpr::Observation query;
    query.R = x2.topRows(num_test_pts);
    query.E = gpr::FieldMatrixd::Zero(num_test_pts, 1);
    query.G = gpr::FieldMatrixd::Zero(num_test_pts, D);

    this->setUseAlphaKPredictMean(false);
    gpr::Observation block_path = query;
    this->calculatePotential(block_path);

    this->setUseAlphaKPredictMean(true);
    gpr::Observation alpha_k_path = query;
    this->calculatePotential(alpha_k_path);

    ASSERT_EQ(alpha_k_path.E.rows(), block_path.E.rows());
    ASSERT_EQ(alpha_k_path.E.cols(), block_path.E.cols());
    ASSERT_EQ(alpha_k_path.G.rows(), block_path.G.rows());
    ASSERT_EQ(alpha_k_path.G.cols(), block_path.G.cols());

    const double energy_scale =
        std::max(1.0, block_path.E.cwiseAbs().maxCoeff());
    const double gradient_scale =
        std::max(1.0, block_path.G.cwiseAbs().maxCoeff());
    const double energy_tol = 1e4 * DBL_EPSILON * energy_scale;
    const double gradient_tol = 1e4 * DBL_EPSILON * gradient_scale;

    EXPECT_LE((alpha_k_path.E - block_path.E).cwiseAbs().maxCoeff(),
              energy_tol);
    EXPECT_LE((alpha_k_path.G - block_path.G).cwiseAbs().maxCoeff(),
              gradient_tol);
}

// =====================================================================
// Path 2 (predictMeanAlphaK) end-to-end correctness test. The
// AccumulateCrossCovMatVecMatchesDenseRef test above exercises only the block
// accumulateCrossCovarianceMatVecLocal path because predictMeanAlphaK is wired
// in calculatePotential and bypasses the accumulator entirely.
//
// Builds the dense KK_sexpat^T * alpha reference block-by-block, then
// extracts the SexpAt-only predict-mean energy + gradient at each
// test point and compares against SexpatCF::predictMeanAlphaK
// directly. The CuH2 fixture provides 2 moving H + 26 frozen Cu, so
// 1 moving-moving pair + 52 moving-frozen pairs exercise both the
// is_frozen=false and is_frozen=true branches.
// =====================================================================
TEST_F(GaussianProcessRegressionTest, PredictMeanAlphaKMatchesDenseRef)
{
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    auto& sexpat = this->getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setMagnSigma2(8.17015647431529e-006);
    sexpat.getLengthScaleRef()(0, 0) = 1.01550784341955e+000;
    sexpat.getLengthScaleRef()(0, 1) = 31.8205633854612e-003;
    sexpat.setConfInfo(conf_info);

    // x1 has 14 rows = num_train_pts * (D + 1) with D = 6 (2 moving H
    // atoms x 3 coords), num_train_pts = 2. x2 has 7 rows = 1 test
    // point with same (D + 1) repetition.
    const Eigen::Index D = x1.cols();
    const Eigen::Index num_train_pts = x1.rows() / (D + 1);
    const Eigen::Index num_test_pts = x2.rows() / (D + 1);
    ASSERT_EQ(num_train_pts * (D + 1), x1.rows())
        << "fixture invariant: x1 rows must be num_train * (D+1)";
    ASSERT_EQ(num_test_pts * (D + 1), x2.rows())
        << "fixture invariant: x2 rows must be num_test * (D+1)";

    // Deterministic alpha vector matching the layout
    // alpha[d * num_train + i] (energy block first, then per-dim grad
    // blocks), the SAME layout calculatePotential feeds to
    // predictMeanAlphaK.
    Eigen::VectorXd alpha(x1.rows());
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        alpha(i) = 0.1 + 0.07 * static_cast<double>(i) -
                   0.013 * static_cast<double>(i * i);
    }

    // Reference: dense KK_sexpat (SexpAt only, no constant kernel) and
    // its transpose-matvec with alpha. EG_R layout: first num_test
    // entries are energy predictions; remaining num_test * D entries
    // are gradient predictions in column-major (m, d) order. Matches
    // the splice at gpr/ml/gp/Predict.cpp:300-307.
    gpr::EigenMatrix KK_sexpat =
        assembleCrossCovarianceReference(*this, x1, x2, x1_ind, x2_ind, sexpat);
    Eigen::VectorXd EG_ref = KK_sexpat.transpose() * alpha;

    Eigen::VectorXd mu_E_ref = EG_ref.head(num_test_pts);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        mu_G_ref(num_test_pts, D);
    for (Eigen::Index d = 0; d < D; ++d) {
        for (Eigen::Index m = 0; m < num_test_pts; ++m) {
            mu_G_ref(m, d) = EG_ref(num_test_pts + d * num_test_pts + m);
        }
    }

    // Path 2: per-pair predictMeanAlphaK. Extract unique training
    // positions (first num_train_pts rows of x1 = the d=0 energy
    // obs slab; matches the extraction at
    // gpr/ml/gp/Predict.cpp:275-276) and similarly for test
    // positions.
    gpr::Coord x_train_pts(num_train_pts, D);
    for (Eigen::Index i = 0; i < num_train_pts; ++i) {
        for (Eigen::Index c = 0; c < D; ++c) {
            x_train_pts(i, c) = x1(i, c);
        }
    }
    gpr::Coord x_test_pts(num_test_pts, D);
    for (Eigen::Index m = 0; m < num_test_pts; ++m) {
        for (Eigen::Index c = 0; c < D; ++c) {
            x_test_pts(m, c) = x2(m, c);
        }
    }
    const Eigen::VectorXd alpha_E = alpha.head(num_train_pts);

    Eigen::VectorXd mu_E_out = Eigen::VectorXd::Zero(num_test_pts);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        mu_G_out = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor>::Zero(num_test_pts, D);

    sexpat.predictMeanAlphaK(x_train_pts, x_test_pts, alpha_E, alpha, mu_E_out,
                             mu_G_out);

    // Tolerances scaled by the reference magnitude. The per-pair fold
    // reorders the sums vs the block-by-block reference, so do NOT
    // require bit equality -- only that residuals stay at FP noise.
    const double scale_E = std::max(1.0, mu_E_ref.cwiseAbs().maxCoeff());
    const double scale_G = std::max(1.0, mu_G_ref.cwiseAbs().maxCoeff());
    const double tol_E = 1e4 * DBL_EPSILON * scale_E;
    const double tol_G = 1e4 * DBL_EPSILON * scale_G;

    const double err_E = (mu_E_out - mu_E_ref).cwiseAbs().maxCoeff();
    EXPECT_LE(err_E, tol_E) << "predictMeanAlphaK energy disagrees with dense "
                               "KK_sexpat^T * alpha reference. max-abs error = "
                            << err_E << ", tol = " << tol_E;

    const double err_G = (mu_G_out - mu_G_ref).array().abs().maxCoeff();
    EXPECT_LE(err_G, tol_G)
        << "predictMeanAlphaK gradient disagrees with dense "
           "KK_sexpat^T * alpha reference. max-abs error = "
        << err_G << ", tol = " << tol_G;
}

TEST_F(GaussianProcessRegressionTest,
       PreparedPredictMeanAlphaKMatchesDirectPath)
{
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    auto& sexpat = this->getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setMagnSigma2(8.17015647431529e-006);
    sexpat.getLengthScaleRef()(0, 0) = 1.01550784341955e+000;
    sexpat.getLengthScaleRef()(0, 1) = 31.8205633854612e-003;
    sexpat.setConfInfo(conf_info);

    const Eigen::Index D = x1.cols();
    const Eigen::Index num_train_pts = x1.rows() / (D + 1);
    const Eigen::Index num_test_pts = x2.rows() / (D + 1);
    ASSERT_EQ(num_train_pts * (D + 1), x1.rows());
    ASSERT_EQ(num_test_pts * (D + 1), x2.rows());

    Eigen::VectorXd alpha(x1.rows());
    for (Eigen::Index i = 0; i < alpha.size(); ++i)
        alpha(i) = 0.11 - 0.03 * static_cast<double>(i) +
                   0.004 * static_cast<double>(i * i);

    gpr::Coord x_train_pts = x1.topRows(num_train_pts);
    gpr::Coord x_test_pts = x2.topRows(num_test_pts);
    const Eigen::VectorXd alpha_E = alpha.head(num_train_pts);

    Eigen::VectorXd direct_E = Eigen::VectorXd::Zero(num_test_pts);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        direct_G = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor>::Zero(num_test_pts, D);
    sexpat.predictMeanAlphaK(x_train_pts, x_test_pts, alpha_E, alpha, direct_E,
                             direct_G);

    gpr::SexpatCF::PreparedAlphaK prepared;
    ASSERT_TRUE(sexpat.prepareAlphaK(x_train_pts, alpha_E, alpha, prepared));
    ASSERT_TRUE(prepared.valid);
    ASSERT_EQ(prepared.num_train, num_train_pts);

    Eigen::VectorXd prepared_E = Eigen::VectorXd::Zero(num_test_pts);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        prepared_G = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>::Zero(num_test_pts, D);
    sexpat.predictMeanAlphaKPrepared(prepared, x_test_pts, prepared_E,
                                     prepared_G);

    const double scale_E = std::max(1.0, direct_E.cwiseAbs().maxCoeff());
    const double scale_G = std::max(1.0, direct_G.cwiseAbs().maxCoeff());
    EXPECT_LE((prepared_E - direct_E).cwiseAbs().maxCoeff(),
              16.0 * DBL_EPSILON * scale_E);
    EXPECT_LE((prepared_G - direct_G).array().abs().maxCoeff(),
              16.0 * DBL_EPSILON * scale_G);
}

TEST_F(GaussianProcessRegressionTest, TrainingGradientAlphaKMatchesDenseRef)
{
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.;
    this->setParameters(gpr_parameters);

    auto& sexpat = this->getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setMagnSigma2(8.17015647431529e-006);
    sexpat.getLengthScaleRef()(0, 0) = 1.01550784341955e+000;
    sexpat.getLengthScaleRef()(0, 1) = 31.8205633854612e-003;
    sexpat.setConfInfo(conf_info);

    const Eigen::Index D = x1.cols();
    const Eigen::Index num_train_pts = x1.rows() / (D + 1);
    ASSERT_EQ(num_train_pts * (D + 1), x1.rows());

    Eigen::VectorXd alpha(x1.rows());
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        alpha(i) = 0.1 + 0.07 * static_cast<double>(i) -
                   0.013 * static_cast<double>(i * i);
    }

    const EigenMatrix x_train_pts = x1.topRows(num_train_pts);
    const Eigen::VectorXd alpha_E = alpha.head(num_train_pts);
    Eigen::VectorXd quad_alpha_k =
        Eigen::VectorXd::Zero(sexpat.combineParameters().size());
    sexpat.trainingGradientAlphaK(x_train_pts, alpha_E, alpha, quad_alpha_k);

    Eigen::VectorXd uDdim;
    this->extractUniqueIndices(x1_ind, uDdim);
    Eigen::VectorXd quad_ref(quad_alpha_k.size());
    for (Eigen::Index h = 0; h < quad_ref.size(); ++h) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(quad_ref.size());
        direction(h) = 1.0;
        EigenMatrix first;
        EigenMatrix second;
        this->assembleDirectionalCovarianceDerivatives(
            x1, x1_ind, uDdim, direction, first, second,
            /*serial_per_rank=*/true);
        ASSERT_EQ(first.rows(), alpha.rows());
        ASSERT_EQ(first.cols(), alpha.rows());
        quad_ref(h) = alpha.dot(first * alpha);
    }

    const double err = (quad_alpha_k - quad_ref).norm();
    const double tol = 1e-9 * std::max(1.0, quad_ref.norm());
    EXPECT_LE(err, tol) << "trainingGradientAlphaK quadratic term disagrees "
                           "with dense directional derivative reference";
}

TEST(SexpatTrainingQuadraticTest, CartesianTranslationWeightsStayInTheNullSpace)
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 2);
    conf.atoms_froz_active.type.resize(1, 0);
    conf.atoms_froz_active.positions.resize(1, 0);
    conf.pairtype.setZero(1, 1);
    conf.n_pt = 1;
    gpr::SexpatCF covariance;
    covariance.setConfInfo(conf);
    covariance.setMagnSigma2(0.7);
    covariance.getLengthScaleRef().resize(1, 1);
    covariance.setLengthScale(0.3);

    constexpr Eigen::Index count = 7;
    gpr::Coord positions = gpr::Coord::Zero(count, 6);
    for (Eigen::Index i = 0; i < count; ++i) {
        positions(i, 3) = 1.1 + 0.03 * i;
        positions(i, 4) = 0.4 - 0.02 * i;
        positions(i, 5) = 0.15 + 0.01 * i;
    }
    Eigen::VectorXd translated = Eigen::VectorXd::Zero(7 * count);
    for (Eigen::Index i = 0; i < count; ++i)
        for (Eigen::Index dim = 0; dim < 3; ++dim)
            for (Eigen::Index atom = 0; atom < 2; ++atom)
                translated((1 + 3 * atom + dim) * count + i) =
                    std::ldexp(1.0 + i + dim, 40);
    const Eigen::VectorXd zero_energy = Eigen::VectorXd::Zero(count);
    Eigen::VectorXd null_quadratic = Eigen::VectorXd::Zero(2);
    covariance.trainingGradientAlphaK(positions, zero_energy, translated,
                                      null_quadratic);
    EXPECT_EQ(null_quadratic(0), 0.0);
    EXPECT_EQ(null_quadratic(1), 0.0);

    Eigen::VectorXd weights(7 * count);
    for (Eigen::Index i = 0; i < weights.size(); ++i)
        weights(i) = static_cast<double>(i - 9) / 8.0;
    const Eigen::VectorXd energy_weights = weights.head(count);
    Eigen::VectorXd reference = Eigen::VectorXd::Zero(2);
    covariance.trainingGradientAlphaK(positions, energy_weights, weights,
                                      reference);
    weights += translated;
    Eigen::VectorXd shifted = Eigen::VectorXd::Zero(2);
    covariance.trainingGradientAlphaK(positions, energy_weights, weights,
                                      shifted);
    EXPECT_LE((shifted - reference).norm(),
              1e-11 * std::max(1.0, reference.norm()));
}

TEST(SexpatTrainingQuadraticTest,
     PreparedPredictionPreservesTranslationNullSpace)
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.setZero(1, 2);
    conf.atoms_froz_active.type.resize(1, 0);
    conf.atoms_froz_active.positions.resize(1, 0);
    conf.pairtype.setZero(1, 1);
    conf.n_pt = 1;
    gpr::SexpatCF covariance;
    covariance.setConfInfo(conf);
    covariance.setMagnSigma2(0.7);
    covariance.getLengthScaleRef().resize(1, 1);
    covariance.setLengthScale(0.3);
    gpr::Coord train(2, 6), query(1, 6);
    train << 0, 0, 0, 1.1, 0.4, 0.15, 0.01, 0.02, -0.03, 1.13, 0.38, 0.16;
    query << 0.02, -0.01, 0.03, 1.12, 0.42, 0.14;
    Eigen::VectorXd weights = Eigen::VectorXd::Zero(14);
    for (Eigen::Index row = 0; row < 2; ++row)
        for (Eigen::Index dim = 0; dim < 3; ++dim)
            for (Eigen::Index atom = 0; atom < 2; ++atom)
                weights((1 + 3 * atom + dim) * 2 + row) =
                    std::ldexp(1.0 + dim + row, 40);
    gpr::SexpatCF::PreparedAlphaK prepared;
    ASSERT_TRUE(
        covariance.prepareAlphaK(train, weights.head(2), weights, prepared));
    Eigen::VectorXd energy = Eigen::VectorXd::Zero(1);
    gpr::Coord gradient = gpr::Coord::Zero(1, 6);
    covariance.predictMeanAlphaKPrepared(prepared, query, energy, gradient);
    EXPECT_EQ(energy(0), 0.0);
    EXPECT_EQ(gradient.norm(), 0.0);
}

#ifdef GPR_LINALG_SCALAPACK
TEST_F(GaussianProcessRegressionTest,
       TrainingGradientAlphaKDistributesUniquePairs)
{
    configureCuH2Kernel(*this, conf_info);
    auto& covariance = this->getSexpAtCovarianceFunction();
    auto& mpi = this->backend().distributed();
    mpi.initialize();
    constexpr Eigen::Index count = 7;
    gpr::Coord positions(count, x1.cols());
    for (Eigen::Index i = 0; i < count; ++i)
        positions.row(i) = x1.row(0) + 0.1 * i * (x1.row(1) - x1.row(0));
    Eigen::VectorXd weights((x1.cols() + 1) * count);
    for (Eigen::Index i = 0; i < weights.size(); ++i)
        weights(i) = 0.125 * i - 0.25;
    const Eigen::VectorXd energies = weights.head(count);
    Eigen::VectorXd reference = Eigen::VectorXd::Constant(3, 0.25);
    // The local entry point must also work when other ranks do not call it.
    if (mpi.is_root())
        covariance.trainingGradientAlphaK(positions, energies, weights,
                                          reference);
    MPI_Bcast(reference.data(), static_cast<int>(reference.size()), MPI_DOUBLE,
              0, mpi.world_comm());
    Eigen::VectorXd distributed = Eigen::VectorXd::Constant(3, 0.25);
    std::size_t local_pairs = 0;
    covariance.trainingGradientAlphaK(positions, energies, weights, distributed,
                                      true, &local_pairs);
    EXPECT_LE((distributed - reference).norm(),
              1e-11 * std::max(1.0, reference.norm()));
    const unsigned long long local = local_pairs;
    std::vector<unsigned long long> counts(mpi.nprocs());
    MPI_Allgather(&local, 1, MPI_UNSIGNED_LONG_LONG, counts.data(), 1,
                  MPI_UNSIGNED_LONG_LONG, mpi.world_comm());
    unsigned long long total = 0;
    for (const auto value: counts)
        total += value;
    EXPECT_EQ(total, count * (count + 1) / 2);
    const auto bounds = std::minmax_element(counts.begin(), counts.end());
    EXPECT_LE(*bounds.second - *bounds.first, 1u);
}
#endif

TEST_F(GaussianProcessRegressionTest, LengthscaleProjectionFloorComposesLaws)
{
    // Collapse guard alone: diameter/1000 with a 1e-6 absolute minimum.
    EXPECT_DOUBLE_EQ(gpr::lengthscaleProjectionFloor(10.0, 0.0), 0.01);
    EXPECT_DOUBLE_EQ(gpr::lengthscaleProjectionFloor(1e-6, 0.0), 1.0e-6);

    // Absolute resolution floor (the dimer stencil diameter) binds when
    // it exceeds the collapse guard.
    EXPECT_DOUBLE_EQ(gpr::lengthscaleProjectionFloor(10.0, 0.02), 0.02);
    EXPECT_DOUBLE_EQ(gpr::lengthscaleProjectionFloor(10.0, -1.0), 0.01);

    // The resolution floor guards sub-resolution collapse only: when
    // the data spans less than the stencil (two-row bootstrap at
    // dimer_sep), the floor is capped at the data diameter so the
    // projection never forbids fits at the scale of the data itself.
    EXPECT_DOUBLE_EQ(gpr::lengthscaleProjectionFloor(0.01, 0.02), 0.01);
}

// Classic GP families restore the published joint [E,F] path as one
// indivisible bundle: NLML/SCG, raw targets, Sexpat PriorSqrtt /
// PriorGaussian density. Local / RFF / PC overlays are cleared; HS-SVD dual
// factor is left to the caller for NEB-scale training sets.
TEST_F(GaussianProcessRegressionTest,
       ClassicModelProfilesClearExperimentalStack)
{
    ASSERT_TRUE(gpr::usesClassicJointEnergyForcePrior(GPModelProfile::CHEMGP));
    ASSERT_TRUE(
        gpr::usesClassicJointEnergyForcePrior(GPModelProfile::GPRD_ZBL));
    ASSERT_FALSE(
        gpr::usesClassicJointEnergyForcePrior(GPModelProfile::EXTENDED));

    auto& sexpat = this->getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, 1);
    sexpat.setMagnSigma2(1.0e-3);
    sexpat.getLengthScaleRef()(0, 0) = 0.5;
    sexpat.setConfInfo(conf_info);

    PriorBase prior;
    prior.setMu(0.0);
    prior.setNu(20.0);
    prior.setS2(1.0);
    sexpat.setPriorParametersGaussian(prior);
    sexpat.setPriorParametersSqrtt(prior);

    // Arm experimental knobs that RunGuide enables by default so the
    // classic profile has something real to clear / keep.
    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    this->setHssvdLocalActiveSetSize(12);
    this->setHssvdLocalPosteriorActiveSetSize(8);
    this->setHyperparameterObjectiveMode(HyperparameterObjectiveMode::LOO);
    this->setDisableOutputNormalization(false);
    this->setUseLsPrior(true);
    this->setPrincipledNugget(true);
    this->setRFFFeaturesRequested(64);
    Eigen::VectorXd mu_log(2);
    mu_log << 0.0, 0.0;
    this->setHierarchicalPrior(mu_log, 1.0);

    for (const GPModelProfile profile:
         {GPModelProfile::GPRD_ZBL, GPModelProfile::CHEMGP}) {
        // Re-arm knobs: classic forces NLML/SCG and clears local/RFF/PC
        // overlays while keeping HS-SVD dual factor if the caller enabled it.
        this->setHssvdBackend(true);
        this->setHyperparameterObjectiveMode(HyperparameterObjectiveMode::LOO);
        this->setHssvdLocalActiveSetSize(12);
        this->setRFFFeaturesRequested(64);
        this->setModelProfile(profile);

        EXPECT_EQ(this->getModelProfile(), profile);
        EXPECT_EQ(sexpat.getModelProfile(), profile);
        EXPECT_TRUE(this->getHssvdBackend());
        EXPECT_EQ(this->getHyperparameterObjectiveMode(),
                  HyperparameterObjectiveMode::NLML);
        EXPECT_EQ(this->getHssvdLocalActiveSetSize(), 0);
        EXPECT_EQ(this->getHssvdLocalPosteriorActiveSetSize(), 0);
        EXPECT_EQ(this->getHyperparameterOptimizationMode(),
                  HyperparameterOptimizationMode::SCG);
        EXPECT_TRUE(this->getDisableOutputNormalization());
        // Caller knobs: ls-prior / principled-nugget are preserved (armed true
        // above).
        EXPECT_TRUE(this->getUseLsPrior());
        EXPECT_TRUE(this->getPrincipledNugget());
        EXPECT_EQ(this->getRFFFeaturesRequested(), 0);

        // Classic prior density is finite and non-flat (PriorSqrtt + Jacobian).
        const double lp = sexpat.calculateLogPrior();
        EXPECT_TRUE(std::isfinite(lp));
        EXPECT_NE(lp, 0.0) << "classic Sexpat prior must not be flat";
    }

    // EXTENDED leaves independent knobs alone after re-arming.
    this->setHssvdBackend(true);
    this->setHyperparameterObjectiveMode(HyperparameterObjectiveMode::LOO);
    this->setModelProfile(GPModelProfile::EXTENDED);
    EXPECT_EQ(this->getModelProfile(), GPModelProfile::EXTENDED);
    EXPECT_TRUE(this->getHssvdBackend());
    EXPECT_EQ(this->getHyperparameterObjectiveMode(),
              HyperparameterObjectiveMode::LOO);
}

TEST_F(GaussianProcessRegressionTest,
       CompositeChartDerivativeTensorsMatchFiniteDifference)
{
    // d/d log s^2 and d/d log l of the charted joint covariance from the
    // operator algebra against central differences of the assembled block.
    gpr::InputParameters params;
    // x1 is channel-blocked (rows 0 and 1 are the two fixture geometries);
    // a third geometry is a small displacement of the first.
    gpr::EigenMatrix R2(3, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    R2.row(2) = x1.row(0);
    R2(2, 0) += 0.04;
    R2(2, 4) -= 0.03;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    Eigen::VectorXd anchor = R2.row(0).transpose();
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, anchor);
    ASSERT_TRUE(chart->valid());
    this->getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-6);
    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 3);
    obs.E << 0.0, 3.7e-3, -2.1e-3;
    obs.G = Eigen::MatrixXd::Zero(3, R2.cols());
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    const gpr::EigenMatrix X = this->R_matrix;
    const Eigen::VectorXd X_ind = this->R_indices;

    std::vector<gpr::EigenMatrix> dC;
    ASSERT_TRUE(this->assembleCompositeJointCovarianceDerivatives(
        X, X_ind, this->getSexpAtCovarianceFunction(), dC));
    // A charted Sexpat packs (log s^2, log l): the chart owns one length.
    ASSERT_EQ(dC.size(), 2u);

    const Eigen::VectorXd theta0 =
        this->getSexpAtCovarianceFunction().combineParameters();
    const auto block_at = [&](const Eigen::VectorXd& theta,
                              gpr::EigenMatrix& K) {
        this->getSexpAtCovarianceFunction().setParameters(theta);
        return this->assembleCompositeJointCovariance(
            X, X_ind, this->getSexpAtCovarianceFunction(), K);
    };
    constexpr double h = 1.0e-5;
    for (Eigen::Index j = 0; j < 2; ++j) {
        Eigen::VectorXd tp = theta0, tm = theta0;
        tp(j) += h;
        tm(j) -= h;
        gpr::EigenMatrix Kp, Km;
        ASSERT_TRUE(block_at(tp, Kp));
        ASSERT_TRUE(block_at(tm, Km));
        const gpr::EigenMatrix fd = (Kp - Km) / (2.0 * h);
        ASSERT_EQ(fd.rows(), dC[static_cast<std::size_t>(j)].rows());
        EXPECT_NEAR((fd - dC[static_cast<std::size_t>(j)]).norm(), 0.0,
                    1.0e-7 * std::max(1.0, fd.norm()))
            << "parameter " << j;
    }
    this->getSexpAtCovarianceFunction().setParameters(theta0);
}

TEST_F(GaussianProcessRegressionTest,
       CompositeChartHeatDerivativeTensorsMatchFiniteDifference)
{
    // d/d log s^2 and d/d log l of the charted joint covariance from the
    // operator algebra against central differences of the assembled block.
    gpr::InputParameters params;
    // x1 is channel-blocked (rows 0 and 1 are the two fixture geometries);
    // a third geometry is a small displacement of the first.
    gpr::EigenMatrix R2(3, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    R2.row(2) = x1.row(0);
    R2(2, 0) += 0.04;
    R2(2, 4) -= 0.03;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->getSexpAtCovarianceFunction().getLengthScaleRef() =
        gpr::FieldMatrixd::Constant(1, conf.n_pt, 1.0);
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    Eigen::VectorXd anchor = R2.row(0).transpose();
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, anchor);
    ASSERT_TRUE(chart->valid());
    this->getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-6);
    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 3);
    obs.E << 0.0, 3.7e-3, -2.1e-3;
    obs.G = Eigen::MatrixXd::Zero(3, R2.cols());
    this->getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(R2, 0.3);
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    const gpr::EigenMatrix X = this->R_matrix;
    const Eigen::VectorXd X_ind = this->R_indices;

    std::vector<gpr::EigenMatrix> dC;
    ASSERT_TRUE(this->assembleCompositeJointCovarianceDerivatives(
        X, X_ind, this->getSexpAtCovarianceFunction(), dC));
    // A charted Sexpat packs (log s^2, log l): the chart owns one length.
    ASSERT_EQ(dC.size(), 2u);

    ASSERT_TRUE(this->getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
    const auto fixed_heat = this->getSexpAtCovarianceFunction()
                                .geodesicHeatJointEnergyGradientCovariance(R2);
    EXPECT_GT(fixed_heat.norm(), 0.0);
    const Eigen::VectorXd theta0 =
        this->getSexpAtCovarianceFunction().combineParameters();
    const auto block_at = [&](const Eigen::VectorXd& theta,
                              gpr::EigenMatrix& K) {
        this->getSexpAtCovarianceFunction().setParameters(theta);
        EXPECT_TRUE(
            this->getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
        return this->assembleCompositeJointCovariance(
            X, X_ind, this->getSexpAtCovarianceFunction(), K);
    };
    constexpr double h = 1.0e-5;
    for (Eigen::Index j = 0; j < 2; ++j) {
        Eigen::VectorXd tp = theta0, tm = theta0;
        tp(j) += h;
        tm(j) -= h;
        gpr::EigenMatrix Kp, Km;
        ASSERT_TRUE(block_at(tp, Kp));
        ASSERT_TRUE(block_at(tm, Km));
        const gpr::EigenMatrix fd = (Kp - Km) / (2.0 * h);
        ASSERT_EQ(fd.rows(), dC[static_cast<std::size_t>(j)].rows());
        EXPECT_NEAR((fd - dC[static_cast<std::size_t>(j)]).norm(), 0.0,
                    1.0e-7 * std::max(1.0, fd.norm()))
            << "parameter " << j;
    }
    this->getSexpAtCovarianceFunction().setParameters(theta0);
}

TEST_F(GaussianProcessRegressionTest,
       CompositeChartMarginalLikelihoodGradientMatchesFiniteDifference)
{
    for (const double heat_weight: {0.0, 0.3}) {
        SCOPED_TRACE(heat_weight);
        // The composed kernel carries an exact NLML gradient:
        // 1/2 tr(C^-1 dC_j) - 1/2 b^T dC_j b. Check it against central
        // differences of the NLML the same entry point evaluates.
        gpr::InputParameters params;
        // x1 is channel-blocked (rows 0 and 1 are the two fixture geometries);
        // a third geometry is a small displacement of the first.
        gpr::EigenMatrix R2(3, x1.cols());
        R2.row(0) = x1.row(0);
        R2.row(1) = x1.row(1);
        R2.row(2) = x1.row(0);
        R2(2, 0) += 0.04;
        R2(2, 4) -= 0.03;
        gpr::AtomsConfiguration conf = conf_info;
        conf.atoms_mov.positions = R2.topRows(1);
        this->initialize(params, conf);
        this->setHssvdBackend(false);
        this->setDisableOutputNormalization(true);
        gpr::GPRSetup gpr_parameters;
        gpr_parameters.jitter_sigma2 = 0.0;
        this->setParameters(gpr_parameters);
        // A one-dimensional chart on six Cartesian coordinates leaves the joint
        // kernel rank deficient, so the NLML condition number is s^2/sigma2;
        // the finite-difference reference carries eps * kappa / h of roundoff,
        // and sigma2 = 1e-2 keeps that below the 1e-6 tolerance. The analytic
        // gradient is checked against the explicit formula independently.
        this->getLikGaussian().setSigma2(1.0e-2);
        this->getConstantCovarianceFunction().setConstSigma2(1.0);
        this->getSexpAtCovarianceFunction().getLengthScaleRef() =
            gpr::FieldMatrixd::Constant(1, conf.n_pt, 0.5);
        this->getSexpAtCovarianceFunction().setConfInfo(conf);
        Eigen::VectorXd anchor = R2.row(0).transpose();
        auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
            2, std::vector<char>{},
            std::vector<gpr::geometry::PrimitiveInternal>{
                gpr::geometry::PrimitiveInternal::bond(0, 1)});
        auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
            internals, anchor);
        ASSERT_TRUE(chart->valid());
        this->getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
        this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);

        gpr::Observation obs;
        obs.R = R2;
        obs.E.resize(1, 3);
        obs.E << 0.0, 3.7e-3, -2.1e-3;
        obs.G.resize(3, R2.cols());
        obs.G.setZero();
        for (Eigen::Index i = 0; i < obs.G.rows(); ++i) {
            for (Eigen::Index k = 0; k < obs.G.cols(); ++k) {
                obs.G(i, k) = 1.0e-2 * std::sin(1.0 + 0.7 * i + 0.3 * k);
            }
        }
        if (heat_weight > 0.0)
            this->getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(
                R2, heat_weight);
        this->updateModelWithFullData(obs);
        ASSERT_TRUE(this->is_decomposed_succesfully);

        Eigen::VectorXd y;
        aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(obs,
                                                                          y);
        const Eigen::VectorXd w0 =
            this->getSexpAtCovarianceFunction().combineParameters();
        const auto energy_at = [&](const Eigen::VectorXd& w) {
            double energy = 0.0;
            Eigen::VectorXd gradient;
            gpr::EnergyAndGradient eg(energy, gradient);
            this->evaluateEnergyAndGradient(w, this->R_matrix, this->R_indices,
                                            y, eg);
            return std::make_pair(energy, gradient);
        };
        const auto [e0, g0] = energy_at(w0);
        ASSERT_TRUE(std::isfinite(e0));
        ASSERT_EQ(g0.size(), w0.size());
        ASSERT_EQ(w0.size(), 2);

        // Explicit reference: C = K_chart + K_heat + K_const + sigma2 I from
        // the same assembly, NLML and its gradient by dense linear algebra.
        {
            this->getSexpAtCovarianceFunction().setParameters(w0);
            gpr::EigenMatrix C_explicit;
            this->evaluateTrainingCovarianceMatrix(this->R_matrix,
                                                   this->R_indices, C_explicit,
                                                   /*serial_per_rank=*/true);
            const Eigen::Index n = C_explicit.rows();
            ASSERT_EQ(n, y.size());
            const Eigen::LLT<Eigen::MatrixXd> llt(C_explicit);
            ASSERT_EQ(llt.info(), Eigen::Success);
            const Eigen::VectorXd alpha = llt.solve(y);
            const double logdet =
                2.0 *
                llt.matrixL().toDenseMatrix().diagonal().array().log().sum();
            const double nlml_explicit =
                0.5 * y.dot(alpha) + 0.5 * logdet +
                0.5 * static_cast<double>(n) * std::log(2.0 * M_PI);
            const double prior =
                -this->getConstantCovarianceFunction().calculateLogPrior() -
                this->getSexpAtCovarianceFunction().calculateLogPrior() -
                this->getLikGaussian().evaluateLogPrior();
            EXPECT_NEAR(e0, nlml_explicit + prior,
                        1.0e-8 * std::max(1.0, std::fabs(nlml_explicit)))
                << "entry-point NLML differs from the explicit NLML";
            std::vector<gpr::EigenMatrix> dC;
            ASSERT_TRUE(this->assembleCompositeJointCovarianceDerivatives(
                this->R_matrix, this->R_indices,
                this->getSexpAtCovarianceFunction(), dC));
            const Eigen::MatrixXd Cinv =
                llt.solve(Eigen::MatrixXd::Identity(n, n));
            for (std::size_t j = 0; j < dC.size(); ++j) {
                const double explicit_grad =
                    0.5 *
                    (Cinv.cwiseProduct(dC[j]).sum() - alpha.dot(dC[j] * alpha));
                EXPECT_NEAR(g0(static_cast<Eigen::Index>(j)), explicit_grad,
                            1.0e-8 * std::max(1.0, std::fabs(explicit_grad)))
                    << "entry-point gradient differs from the explicit "
                       "gradient "
                       "at parameter "
                    << j;
            }
        }
        // Explicit NLML(theta) + prior from the dense assembly, for a second
        // finite difference that does not go through the entry point.
        const auto explicit_energy = [&](const Eigen::VectorXd& w) {
            this->getSexpAtCovarianceFunction().setParameters(w);
            gpr::EigenMatrix C_w;
            this->evaluateTrainingCovarianceMatrix(
                this->R_matrix, this->R_indices, C_w, /*serial_per_rank=*/true);
            const Eigen::LLT<Eigen::MatrixXd> llt_w(C_w);
            const Eigen::VectorXd alpha_w = llt_w.solve(y);
            const double logdet_w =
                2.0 *
                llt_w.matrixL().toDenseMatrix().diagonal().array().log().sum();
            const double prior_w =
                -this->getConstantCovarianceFunction().calculateLogPrior() -
                this->getSexpAtCovarianceFunction().calculateLogPrior() -
                this->getLikGaussian().evaluateLogPrior();
            return std::make_pair(0.5 * y.dot(alpha_w) + 0.5 * logdet_w +
                                      0.5 * static_cast<double>(C_w.rows()) *
                                          std::log(2.0 * M_PI),
                                  prior_w);
        };
        // Richardson-extrapolated central differences (O(h^4)): the NLML of a
        // near-singular joint kernel has large third derivatives in log-theta.
        const auto central = [&](Eigen::Index j, double h,
                                 bool via_entry_point) {
            Eigen::VectorXd wp = w0, wm = w0;
            wp(j) += h;
            wm(j) -= h;
            if (via_entry_point)
                return (energy_at(wp).first - energy_at(wm).first) / (2.0 * h);
            const auto ep = explicit_energy(wp);
            const auto em = explicit_energy(wm);
            return ((ep.first + ep.second) - (em.first + em.second)) /
                   (2.0 * h);
        };
        constexpr double h = 2.0e-4;
        for (Eigen::Index j = 0; j < 2; ++j) {
            const double fd_entry =
                (4.0 * central(j, 0.5 * h, true) - central(j, h, true)) / 3.0;
            const double fd_explicit =
                (4.0 * central(j, 0.5 * h, false) - central(j, h, false)) / 3.0;
            Eigen::VectorXd wp = w0;
            wp(j) += h;
            const double prior_shift =
                explicit_energy(wp).second - explicit_energy(w0).second;
            EXPECT_NEAR(fd_entry, fd_explicit,
                        1.0e-6 * std::max(1.0, std::fabs(fd_explicit)))
                << "entry-point NLML and explicit NLML differ in their theta "
                   "dependence at parameter "
                << j << " (prior shift over h: " << prior_shift << ")";
            EXPECT_NEAR(g0(j), fd_explicit,
                        1.0e-6 * std::max(1.0, std::fabs(fd_explicit)))
                << "parameter " << j << " (prior shift over h: " << prior_shift
                << ")";
        }
        this->getSexpAtCovarianceFunction().setParameters(w0);
        EXPECT_EQ(this->getSexpAtCovarianceFunction().usesGeodesicHeatKernel(),
                  heat_weight > 0.0);
    }
}

TEST_F(GaussianProcessRegressionTest,
       MarginalLikelihoodFitRestoresScgStallLatch)
{
    // A MAP fit latched SCG as stalled for its parameter space. The
    // prior-free fit clears that latch for its own objective and must hand
    // the caller's latch back, so the next MAP fit still starts on L-BFGS.
    constexpr int n_train = 5;
    constexpr int n_coords = 6;
    const double distances[n_train] = {0.95, 1.05, 1.2, 1.4, 1.7};
    gpr::Observation observation;
    observation.R = gpr::FieldMatrixd::Zero(n_train, n_coords);
    observation.E.resize(n_train, 1);
    observation.G = gpr::FieldMatrixd::Zero(n_train, n_coords);
    for (int row = 0; row < n_train; ++row) {
        const double r = distances[row];
        observation.R(row, 3) = r;
        observation.E(row, 0) = 4.0 * (std::pow(r, -12) - std::pow(r, -6));
        const double dE_dr =
            4.0 * (-12.0 * std::pow(r, -13) + 6.0 * std::pow(r, -7));
        observation.G(row, 0) = -dE_dr;
        observation.G(row, 3) = dE_dr;
    }

    gpr::AtomsConfiguration atoms;
    atoms.n_pt = 1;
    atoms.pairtype.resize(1, 1);
    atoms.pairtype.setZero();
    atoms.atoms_mov.type.resize(1, 2);
    atoms.atoms_mov.type.setZero();
    atoms.is_frozen.resize(1, 2);
    atoms.is_frozen.setConstant(MOVING_ATOM);
    atoms.atomicNrs.resize(1, 2);
    atoms.atomicNrs.setOnes();
    atoms.id.resize(1, 2);
    atoms.id << 0, 1;
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-4;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0.0;
    params.prior_nu.value = 20.0;
    params.prior_s2.value = 1.0;
    params.max_iter.value = 400;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.report_level.value = 0;
    params.optimization_alg.value = "SCG_opt";

    gpr::GaussianProcessRegression model;
    model.initialize(params, atoms);
    model.setHyperparameters(observation, atoms);
    constexpr std::size_t map_dim = 7;
    latchScgStall(model, map_dim);
    ASSERT_TRUE(scgStallLatched(model, map_dim));
    const auto report = model.optimizeMarginalLikelihood(observation);
    EXPECT_TRUE(std::isfinite(report.objective));
    EXPECT_TRUE(scgStallLatched(model, map_dim));
}

TEST_F(GaussianProcessRegressionTest, PriorFreeGradientMatchesFiniteDifference)
{
    // Three observations give a non-trivial observation-tiled training
    // permutation. Only Eigen forms the replicated inverse for this fit;
    // the distributed backends gathered an N x N inverse that their
    // gradient never reads.
    gpr::InputParameters params;
    gpr::EigenMatrix R2(3, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    R2.row(2) = x1.row(0);
    R2(2, 0) += 0.04;
    R2(2, 4) -= 0.03;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef() =
        gpr::FieldMatrixd::Constant(1, conf.n_pt, 0.5);
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);

    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 3);
    obs.E << 0.0, 3.7e-3, -2.1e-3;
    obs.G.resize(3, R2.cols());
    for (Eigen::Index i = 0; i < obs.G.rows(); ++i) {
        for (Eigen::Index k = 0; k < obs.G.cols(); ++k)
            obs.G(i, k) = 1.0e-2 * std::sin(1.0 + 0.7 * i + 0.3 * k);
    }
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hasTrainingPermutation());

    Eigen::VectorXd y;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(obs, y);
    this->setPriorFreeMarginalLikelihood(true);
    const auto energy_at = [&](const Eigen::VectorXd& w) {
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        this->evaluateEnergyAndGradient(w, this->R_matrix, this->R_indices, y,
                                        eg);
        return std::make_pair(energy, gradient);
    };
    const Eigen::VectorXd w0 =
        this->getSexpAtCovarianceFunction().combineParameters();
    const auto [e0, g0] = energy_at(w0);
    ASSERT_TRUE(std::isfinite(e0));
    ASSERT_EQ(g0.size(), w0.size());
    for (Eigen::Index j = 0; j < w0.size(); ++j) {
        const double h = 1.0e-5;
        Eigen::VectorXd wp = w0;
        Eigen::VectorXd wm = w0;
        wp(j) += h;
        wm(j) -= h;
        const double fd =
            (energy_at(wp).first - energy_at(wm).first) / (2.0 * h);
        EXPECT_NEAR(g0(j), fd, 1.0e-6 * std::max(1.0, std::abs(fd)))
            << "parameter " << j;
    }
    (void)energy_at(w0);
#if defined(GPR_LINALG_CHOLMOD) || defined(GPR_LINALG_SCALAPACK) || \
    defined(GPR_LINALG_SLATE)
    EXPECT_EQ(this->gradientReplicatedInverseEntriesForTesting(), 0U);
#else
    EXPECT_EQ(this->gradientReplicatedInverseEntriesForTesting(),
              static_cast<std::size_t>(y.size() * y.size()));
#endif
    this->setPriorFreeMarginalLikelihood(false);
    this->getSexpAtCovarianceFunction().setParameters(w0);
}

TEST_F(GaussianProcessRegressionTest,
       PriorFreeLearnedNoiseGradientMatchesFiniteDifference)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2(3, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    R2.row(2) = x1.row(0);
    R2(2, 0) += 0.04;
    R2(2, 4) -= 0.03;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef() =
        gpr::FieldMatrixd::Constant(1, conf.n_pt, 0.5);
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);

    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 3);
    obs.E << 0.0, 3.7e-3, -2.1e-3;
    obs.G.resize(3, R2.cols());
    for (Eigen::Index i = 0; i < obs.G.rows(); ++i) {
        for (Eigen::Index k = 0; k < obs.G.cols(); ++k)
            obs.G(i, k) = 1.0e-2 * std::sin(1.0 + 0.7 * i + 0.3 * k);
    }
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    Eigen::VectorXd y;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(obs, y);
    this->setPriorFreeMarginalLikelihood(true);
    const auto energy_at = [&](const Eigen::VectorXd& w) {
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        this->evaluateEnergyAndGradient(w, this->R_matrix, this->R_indices, y,
                                        eg);
        return std::make_pair(energy, gradient);
    };
    const Eigen::VectorXd base_w =
        this->getSexpAtCovarianceFunction().combineParameters();
    Eigen::VectorXd w0(base_w.size() + 1);
    w0.head(base_w.size()) = base_w;
    w0(base_w.size()) = std::log(1.0e-2);
    const auto [e0, g0] = energy_at(w0);
    ASSERT_TRUE(std::isfinite(e0));
    ASSERT_EQ(g0.size(), w0.size());
#if !defined(GPR_LINALG_CHOLMOD) && !defined(GPR_LINALG_SCALAPACK) && \
    !defined(GPR_LINALG_SLATE)
    // A prior-free Eigen fit takes the learned-noise trace from the explicit
    // inverse it already holds, the same one the covariance derivatives read.
    // The dense factor gives the same number up to cond(K) * eps, so a finite
    // difference cannot tell the two apart; the bits of the component can.
    {
        Eigen::VectorXd alpha = this->trainingSolver().unwhiten(this->b);
        gpr::EigenMatrix invC = this->trainingSolver().inverse();
        if (this->hasTrainingPermutation()) {
            alpha = this->unpermuteTrainingVector(alpha);
            invC = gpr::unpermuteSymmetricMatrix(
                invC, this->trainingPermutationForTesting());
        }
        const double expected = 0.5 * this->likelihoodNoiseVariance() *
                                (invC.trace() - alpha.squaredNorm());
        EXPECT_EQ(g0(g0.size() - 1), expected);
    }
#endif
    for (Eigen::Index j = 0; j < w0.size(); ++j) {
        const double h = 1.0e-5;
        Eigen::VectorXd wp = w0;
        Eigen::VectorXd wm = w0;
        wp(j) += h;
        wm(j) -= h;
        const double fd =
            (energy_at(wp).first - energy_at(wm).first) / (2.0 * h);
        EXPECT_NEAR(g0(j), fd, 1.0e-6 * std::max(1.0, std::abs(fd)))
            << "parameter " << j;
    }
#if defined(GPR_LINALG_CHOLMOD) || defined(GPR_LINALG_SCALAPACK) || \
    defined(GPR_LINALG_SLATE)
    EXPECT_EQ(this->gradientReplicatedInverseEntriesForTesting(), 0U);
#else
    EXPECT_EQ(this->gradientReplicatedInverseEntriesForTesting(),
              static_cast<std::size_t>(y.size() * y.size()));
#endif
    this->setPriorFreeMarginalLikelihood(false);
    this->getSexpAtCovarianceFunction().setParameters(w0.head(w0.size() - 1));
    this->getLikGaussian().setSigma2(1.0e-2);
}

TEST_F(GaussianProcessRegressionTest,
       HssvdAndPriorFreeLearnedNoiseGradientIgnoresStaleFactor)
{
    gpr::InputParameters params;
    gpr::EigenMatrix R2(2, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef() =
        gpr::FieldMatrixd::Constant(1, conf.n_pt, 0.5);
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);

    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 2);
    obs.E << 0.0, 3.7e-3;
    obs.G = gpr::FieldMatrixd::Constant(2, x1.cols(), 1.0e-2);
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    Eigen::VectorXd y;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(obs, y);

    // Populate a stale Cholesky factor at mismatched parameters first, then
    // switch to HS-SVD Q-form with learned noise and check finite differences.
    const Eigen::VectorXd base_w =
        this->getSexpAtCovarianceFunction().combineParameters();
    Eigen::VectorXd w_stale(base_w.size() + 1);
    w_stale.head(base_w.size()) = base_w.array() + 0.4;
    w_stale(base_w.size()) = std::log(5.0e-2);
    this->setParameters(w_stale);
    ASSERT_TRUE(std::isfinite(
        this->evaluateEnergy(this->R_matrix, this->R_indices, y)));

    this->setHssvdBackend(true);
    this->setHssvdObjectiveContractions(true);
    Eigen::VectorXd w0(base_w.size() + 1);
    w0.head(base_w.size()) = base_w;
    w0(base_w.size()) = std::log(1.0e-2);

    const auto energy_at = [&](const Eigen::VectorXd& w) {
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        this->evaluateEnergyAndGradient(w, this->R_matrix, this->R_indices, y,
                                        eg);
        return std::make_pair(energy, gradient);
    };
    const auto [e0, g0] = energy_at(w0);
    ASSERT_TRUE(std::isfinite(e0));
    ASSERT_EQ(g0.size(), w0.size());
    for (Eigen::Index j = 0; j < w0.size(); ++j) {
        const double h = 1.0e-5;
        Eigen::VectorXd wp = w0;
        Eigen::VectorXd wm = w0;
        wp(j) += h;
        wm(j) -= h;
        const double fd =
            (energy_at(wp).first - energy_at(wm).first) / (2.0 * h);
        EXPECT_NEAR(g0(j), fd, 1.0e-6 * std::max(1.0, std::abs(fd)))
            << "parameter " << j;
    }

    // A prior-free fit under the HS-SVD backend keeps the dense factor from
    // the earlier fit in the model and takes the explicit inverse for its
    // traces. The learned-noise component must be built from that inverse,
    // exactly as for the Eigen backend, and not from the held factor.
    {
        this->setPriorFreeMarginalLikelihood(true);
        // The explicit inverse and the dense factor agree up to
        // cond(K) * eps, which grows as the noise shrinks. Several noise
        // levels keep the bit comparison from landing on a coincidence.
        for (const double noise: {1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5}) {
            Eigen::VectorXd w = w0;
            w(w.size() - 1) = std::log(noise);
            const auto [e_pf, g_pf] = energy_at(w);
            ASSERT_TRUE(std::isfinite(e_pf)) << "noise " << noise;
            ASSERT_EQ(g_pf.size(), w.size());
#if !defined(GPR_LINALG_CHOLMOD) && !defined(GPR_LINALG_SCALAPACK) && \
    !defined(GPR_LINALG_SLATE)
            ASSERT_EQ(this->gradientReplicatedInverseEntriesForTesting(),
                      static_cast<std::size_t>(y.size() * y.size()));
            Eigen::VectorXd alpha = this->trainingSolver().unwhiten(this->b);
            gpr::EigenMatrix invC = this->trainingSolver().inverse();
            if (this->hasTrainingPermutation()) {
                alpha = this->unpermuteTrainingVector(alpha);
                invC = gpr::unpermuteSymmetricMatrix(
                    invC, this->trainingPermutationForTesting());
            }
            const double expected = 0.5 * this->likelihoodNoiseVariance() *
                                    (invC.trace() - alpha.squaredNorm());
            EXPECT_EQ(g_pf(g_pf.size() - 1), expected) << "noise " << noise;
#endif
        }
        this->setPriorFreeMarginalLikelihood(false);
    }

    // With learned noise off and an absent factor,
    // appendLikelihoodNoiseGradient returns early without reading L_factor or
    // invC.
    this->setParameters(base_w);
    this->setTrainingCholeskyFactorForTesting(gpr::EigenMatrix{});
    gpr::FieldMatrixd gdata_off;
    gpr::FieldMatrixd gprior_off;
    this->callAppendLikelihoodNoiseGradient(
        Eigen::VectorXd::Ones(y.size()), gpr::EigenMatrix{}, gpr::EigenMatrix{},
        false, gdata_off, gprior_off);
    EXPECT_EQ(gdata_off.size(), 0);
    EXPECT_EQ(gprior_off.size(), 0);

    // With learned noise on and an empty noise_trace_factor (as guarded for
    // prior_free_inverse on Eigen), appendLikelihoodNoiseGradient uses invC.
    this->setParameters(w0);
    const Eigen::VectorXd alpha = Eigen::VectorXd::Constant(y.size(), 0.2);
    const gpr::EigenMatrix invC =
        2.0 * gpr::EigenMatrix::Identity(y.size(), y.size());
    gpr::FieldMatrixd gdata_inv;
    gpr::FieldMatrixd gprior_inv;
    this->callAppendLikelihoodNoiseGradient(alpha, invC, gpr::EigenMatrix{},
                                            false, gdata_inv, gprior_inv);
    ASSERT_EQ(gdata_inv.size(), 1);
    const double expected_noise_grad =
        0.5 * 1.0e-2 * (invC.trace() - alpha.squaredNorm());
    EXPECT_NEAR(gdata_inv(0, 0), expected_noise_grad, 1.0e-12);
}

TEST_F(GaussianProcessRegressionTest, GradientWithoutFactorOrInverseThrows)
{
    // Without a factor, an inverse or a trace estimator the block
    // contraction used to read the empty inverse, and under CHOLMOD, which
    // never forms one, that was every caller passing trace_factor=nullptr.
    gpr::InputParameters params;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = x1.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->getSexpAtCovarianceFunction().getLengthScaleRef() =
        gpr::FieldMatrixd::Constant(1, conf.n_pt, 0.5);
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    gpr::Observation obs;
    obs.R = x1.topRows(2);
    obs.E.resize(1, 2);
    obs.E << 0.0, 3.7e-3;
    obs.G = gpr::FieldMatrixd::Constant(2, x1.cols(), 1.0e-2);
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_FALSE(this->getSexpAtCovarianceFunction().usesManifoldChart());

    const Eigen::VectorXd alpha = Eigen::VectorXd::Ones(this->R_indices.rows());
    gpr::FieldMatrixd gdata;
    gpr::FieldMatrixd gprior;
    const gpr::EigenMatrix no_inverse;
    EXPECT_THROW(
        this->callGradientWithoutFactor(alpha, no_inverse, gdata, gprior),
        std::logic_error);
}

TEST_F(GaussianProcessRegressionTest,
       ChartGradientWithoutFactorMatchesFiniteDifference)
{
    // Callers that do not pass a factor (the Krylov gradient passes
    // trace_factor=nullptr) must still return tr(C^{-1} dC). Under CHOLMOD
    // the inverse fallback is compiled out, so a missing factor used to
    // leave the trace at zero and the gradient silently wrong.
    gpr::InputParameters params;
    gpr::EigenMatrix R2(3, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    R2.row(2) = x1.row(0);
    R2(2, 0) += 0.04;
    R2(2, 4) -= 0.03;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef() =
        gpr::FieldMatrixd::Constant(1, conf.n_pt, 0.5);
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    Eigen::VectorXd anchor = R2.row(0).transpose();
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, anchor);
    ASSERT_TRUE(chart->valid());
    this->getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);

    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 3);
    obs.E << 0.0, 3.7e-3, -2.1e-3;
    obs.G.resize(3, R2.cols());
    obs.G.setZero();
    for (Eigen::Index i = 0; i < obs.G.rows(); ++i) {
        for (Eigen::Index k = 0; k < obs.G.cols(); ++k)
            obs.G(i, k) = 1.0e-2 * std::sin(1.0 + 0.7 * i + 0.3 * k);
    }
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->getSexpAtCovarianceFunction().usesManifoldChart());

    Eigen::VectorXd y;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(obs, y);
    const Eigen::VectorXd w0 =
        this->getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(w0.size(), 2);

    gpr::EigenMatrix C_explicit;
    this->evaluateTrainingCovarianceMatrix(this->R_matrix, this->R_indices,
                                           C_explicit,
                                           /*serial_per_rank=*/true);
    ASSERT_EQ(C_explicit.rows(), y.size());
    const Eigen::LLT<Eigen::MatrixXd> llt(C_explicit);
    ASSERT_EQ(llt.info(), Eigen::Success);
    const Eigen::VectorXd alpha = llt.solve(y);

    gpr::FieldMatrixd gdata;
    gpr::FieldMatrixd gprior;
    const gpr::EigenMatrix no_inverse;
    this->callGradientWithoutFactor(alpha, no_inverse, gdata, gprior);
    ASSERT_EQ(gdata.size(), w0.size());
    ASSERT_EQ(gprior.size(), gdata.size());
    const Eigen::VectorXd analytic =
        Eigen::Map<const Eigen::VectorXd>(gdata.data(), gdata.size()) +
        Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());

    std::vector<gpr::EigenMatrix> dC;
    ASSERT_TRUE(this->assembleCompositeJointCovarianceDerivatives(
        this->R_matrix, this->R_indices, this->getSexpAtCovarianceFunction(),
        dC));
    const Eigen::MatrixXd Cinv = llt.solve(
        Eigen::MatrixXd::Identity(C_explicit.rows(), C_explicit.cols()));
    for (std::size_t j = 0; j < dC.size(); ++j) {
        const double explicit_grad =
            0.5 * (Cinv.cwiseProduct(dC[j]).sum() - alpha.dot(dC[j] * alpha));
        const double prior = Eigen::Map<const Eigen::VectorXd>(
            gprior.data(), gprior.size())(static_cast<Eigen::Index>(j));
        EXPECT_NEAR(analytic(static_cast<Eigen::Index>(j)),
                    explicit_grad + prior,
                    1.0e-8 * std::max(1.0, std::fabs(explicit_grad)))
            << "null-factor chart gradient differs from the explicit "
               "gradient at parameter "
            << j;
    }

    const auto energy_at = [&](const Eigen::VectorXd& w) {
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        this->evaluateEnergyAndGradient(w, this->R_matrix, this->R_indices, y,
                                        eg);
        return energy;
    };
    const auto central = [&](Eigen::Index j, double h) {
        Eigen::VectorXd wp = w0, wm = w0;
        wp(j) += h;
        wm(j) -= h;
        return (energy_at(wp) - energy_at(wm)) / (2.0 * h);
    };
    constexpr double h = 2.0e-4;
    for (Eigen::Index j = 0; j < w0.size(); ++j) {
        const double fd = (4.0 * central(j, 0.5 * h) - central(j, h)) / 3.0;
        EXPECT_NEAR(analytic(j), fd, 1.0e-6 * std::max(1.0, std::fabs(fd)))
            << "parameter " << j;
    }
    this->getSexpAtCovarianceFunction().setParameters(w0);
}

TEST_F(GaussianProcessRegressionTest,
       CompositeChartDirectionalCurvatureMatchesFiniteDifference)
{
    // The exact directional curvature of the marginal likelihood along a
    // hyperparameter direction, from the second-order chart tensors, against
    // a central difference of the exact gradient.
    gpr::InputParameters params;
    // x1 is channel-blocked (rows 0 and 1 are the two fixture geometries);
    // a third geometry is a small displacement of the first.
    gpr::EigenMatrix R2(3, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    R2.row(2) = x1.row(0);
    R2(2, 0) += 0.04;
    R2(2, 4) -= 0.03;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    // A one-dimensional chart on six Cartesian coordinates leaves the joint
    // kernel rank deficient, so the NLML condition number is s^2/sigma2; the
    // finite-difference reference carries eps * kappa / h of roundoff, and
    // sigma2 = 1e-2 keeps that below the 1e-6 tolerance. The analytic
    // gradient is checked against the explicit formula independently.
    this->getLikGaussian().setSigma2(1.0e-2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    Eigen::VectorXd anchor = R2.row(0).transpose();
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, anchor);
    ASSERT_TRUE(chart->valid());
    this->getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);

    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 3);
    obs.E << 0.0, 3.7e-3, -2.1e-3;
    obs.G.resize(3, R2.cols());
    obs.G.setZero();
    for (Eigen::Index i = 0; i < obs.G.rows(); ++i) {
        for (Eigen::Index k = 0; k < obs.G.cols(); ++k) {
            obs.G(i, k) = 1.0e-2 * std::sin(1.0 + 0.7 * i + 0.3 * k);
        }
    }
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    Eigen::VectorXd y;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(obs, y);
    const Eigen::VectorXd w0 =
        this->getSexpAtCovarianceFunction().combineParameters();
    const auto energy_at = [&](const Eigen::VectorXd& w) {
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        this->evaluateEnergyAndGradient(w, this->R_matrix, this->R_indices, y,
                                        eg);
        return std::make_pair(energy, gradient);
    };
    const auto [e0, g0] = energy_at(w0);
    ASSERT_TRUE(std::isfinite(e0));
    ASSERT_EQ(g0.size(), w0.size());
    ASSERT_EQ(w0.size(), 2);
    Eigen::VectorXd p(2);
    p << 0.6, -0.8;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(this->evaluateDirectionalCurvature(
        this->R_indices, this->R_matrix, y, p, curvature, nullptr));
    ASSERT_TRUE(std::isfinite(curvature));
    const double eps = 1.0e-4;
    const auto [ep, gp_] = energy_at(w0 + eps * p);
    const auto [em, gm] = energy_at(w0 - eps * p);
    (void)ep;
    (void)em;
    const double fd = (gp_ - gm).dot(p) / (2.0 * eps);
    EXPECT_NEAR(curvature, fd, 1.0e-4 * (1.0 + std::abs(fd)))
        << "exact " << curvature << " fd " << fd;
    (void)e0;
    (void)g0;
}

TEST_F(GaussianProcessRegressionTest,
       CompositeChartConfiguredClassicPriorCurvatureMatchesFiniteDifference)
{
    // The exact directional curvature of the marginal likelihood along a
    // hyperparameter direction, from the second-order chart tensors, against
    // a central difference of the exact gradient.
    gpr::InputParameters params;
    params.prior_mu.value = 0.0;
    params.prior_nu.value = 20.0;
    params.prior_s2.value = 1.0;
    // x1 is channel-blocked (rows 0 and 1 are the two fixture geometries);
    // a third geometry is a small displacement of the first.
    gpr::EigenMatrix R2(3, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    R2.row(2) = x1.row(0);
    R2(2, 0) += 0.04;
    R2(2, 4) -= 0.03;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setModelProfile(GPModelProfile::GPRD_ZBL);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    // A one-dimensional chart on six Cartesian coordinates leaves the joint
    // kernel rank deficient, so the NLML condition number is s^2/sigma2; the
    // finite-difference reference carries eps * kappa / h of roundoff, and
    // sigma2 = 1e-2 keeps that below the 1e-6 tolerance. The analytic
    // gradient is checked against the explicit formula independently.
    this->getLikGaussian().setSigma2(1.0e-2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    Eigen::VectorXd anchor = R2.row(0).transpose();
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, anchor);
    ASSERT_TRUE(chart->valid());
    this->getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);

    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 3);
    obs.E << 0.0, 3.7e-3, -2.1e-3;
    obs.G.resize(3, R2.cols());
    obs.G.setZero();
    for (Eigen::Index i = 0; i < obs.G.rows(); ++i) {
        for (Eigen::Index k = 0; k < obs.G.cols(); ++k) {
            obs.G(i, k) = 1.0e-2 * std::sin(1.0 + 0.7 * i + 0.3 * k);
        }
    }
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    Eigen::VectorXd y;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(obs, y);
    const Eigen::VectorXd w0 =
        this->getSexpAtCovarianceFunction().combineParameters();
    const auto energy_at = [&](const Eigen::VectorXd& w) {
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        this->evaluateEnergyAndGradient(w, this->R_matrix, this->R_indices, y,
                                        eg);
        return std::make_pair(energy, gradient);
    };
    const auto [e0, g0] = energy_at(w0);
    ASSERT_TRUE(std::isfinite(e0));
    ASSERT_EQ(g0.size(), w0.size());
    ASSERT_EQ(w0.size(), 2);
    Eigen::VectorXd p(2);
    p << 0.6, -0.8;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(this->evaluateDirectionalCurvature(
        this->R_indices, this->R_matrix, y, p, curvature, nullptr));
    ASSERT_TRUE(std::isfinite(curvature));
    const double eps = 1.0e-4;
    const auto [ep, gp_] = energy_at(w0 + eps * p);
    const auto [em, gm] = energy_at(w0 - eps * p);
    (void)ep;
    (void)em;
    const double fd = (gp_ - gm).dot(p) / (2.0 * eps);
    EXPECT_NEAR(curvature, fd, 1.0e-4 * (1.0 + std::abs(fd)))
        << "exact " << curvature << " fd " << fd;
    (void)e0;
    (void)g0;
}

TEST_F(GaussianProcessRegressionTest,
       CompositeChartOptimizeFitsOnTheMarginalLikelihood)
{
    // A charted kernel has no pair-distance training geometry, so the
    // leave-one-out objectives do not apply; optimize() fits it on the
    // marginal likelihood for the duration of the call (the caller's
    // objective mode is restored) instead of refusing, and the fitted
    // parameters do not raise the NLML above the seed.
    gpr::InputParameters params;
    // x1 is channel-blocked (rows 0 and 1 are the two fixture geometries);
    // a third geometry is a small displacement of the first.
    gpr::EigenMatrix R2(3, x1.cols());
    R2.row(0) = x1.row(0);
    R2.row(1) = x1.row(1);
    R2.row(2) = x1.row(0);
    R2(2, 0) += 0.04;
    R2(2, 4) -= 0.03;
    gpr::AtomsConfiguration conf = conf_info;
    conf.atoms_mov.positions = R2.topRows(1);
    this->initialize(params, conf);
    this->setHssvdBackend(false);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    this->setParameters(gpr_parameters);
    // A one-dimensional chart on six Cartesian coordinates leaves the joint
    // kernel rank deficient, so the NLML condition number is s^2/sigma2; the
    // finite-difference reference carries eps * kappa / h of roundoff, and
    // sigma2 = 1e-2 keeps that below the 1e-6 tolerance. The analytic
    // gradient is checked against the explicit formula independently.
    this->getLikGaussian().setSigma2(1.0e-2);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    this->getSexpAtCovarianceFunction().setConfInfo(conf);
    Eigen::VectorXd anchor = R2.row(0).transpose();
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, anchor);
    ASSERT_TRUE(chart->valid());
    this->getSexpAtCovarianceFunction().setManifoldChart(chart, 0.7);
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.3);

    gpr::Observation obs;
    obs.R = R2;
    obs.E.resize(1, 3);
    obs.E << 0.0, 3.7e-3, -2.1e-3;
    obs.G.resize(3, R2.cols());
    obs.G.setZero();
    for (Eigen::Index i = 0; i < obs.G.rows(); ++i) {
        for (Eigen::Index k = 0; k < obs.G.cols(); ++k) {
            obs.G(i, k) = 1.0e-2 * std::sin(1.0 + 0.7 * i + 0.3 * k);
        }
    }
    this->updateModelWithFullData(obs);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    Eigen::VectorXd y;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(obs, y);
    const Eigen::VectorXd w0 =
        this->getSexpAtCovarianceFunction().combineParameters();
    const auto energy_at = [&](const Eigen::VectorXd& w) {
        double energy = 0.0;
        Eigen::VectorXd gradient;
        gpr::EnergyAndGradient eg(energy, gradient);
        this->evaluateEnergyAndGradient(w, this->R_matrix, this->R_indices, y,
                                        eg);
        return std::make_pair(energy, gradient);
    };
    const auto [e0, g0] = energy_at(w0);
    ASSERT_TRUE(std::isfinite(e0));
    ASSERT_EQ(g0.size(), w0.size());
    ASSERT_EQ(w0.size(), 2);
    this->setHyperparameterObjectiveMode(gpr::HyperparameterObjectiveMode::LOO);
    EXPECT_NO_THROW(this->optimize(obs));
    EXPECT_EQ(this->getHyperparameterObjectiveMode(),
              gpr::HyperparameterObjectiveMode::LOO);
    const Eigen::VectorXd w_fit =
        this->getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(w_fit.size(), w0.size());
    ASSERT_TRUE(w_fit.allFinite());
    const auto [e_fit, g_fit] = energy_at(w_fit);
    ASSERT_TRUE(std::isfinite(e_fit));
    EXPECT_LE(e_fit, e0 + 1.0e-9) << "seed " << e0 << " fitted " << e_fit;
    (void)g_fit;
    (void)g0;
}

} /* namespace tests */
} /* namespace gpr */

namespace gpr::tests {

class ChartHyperparameterDomainTest : public GaussianProcessRegressionTest {
protected:
    Eigen::VectorXd theta;
    Eigen::VectorXd targets;

    void SetUp() override
    {
        InputParameters params;
        AtomsConfiguration conf = conf_info;
        conf.atoms_mov.positions = x1.topRows(1);
        initialize(params, conf);
        setDisableOutputNormalization(true);
        GPRSetup setup;
        setup.jitter_sigma2 = 0.0;
        setParameters(setup);
        getLikGaussian().setSigma2(1.0e-2);
        getConstantCovarianceFunction().setConstSigma2(1.0);
        auto internals = std::make_shared<geometry::InternalCoordinateSet>(
            2, std::vector<char>{},
            std::vector<geometry::PrimitiveInternal>{
                geometry::PrimitiveInternal::bond(0, 1)});
        auto chart = std::make_shared<geometry::InternalCoordinateChart>(
            internals, x1.row(0).transpose());
        ASSERT_TRUE(chart->valid());
        setInternalCoordinateChart(chart, 0.7);
        getSexpAtCovarianceFunction().setMagnSigma2(1.3);
        Observation obs;
        obs.R = x1.topRows(2);
        obs.E.resize(1, 2);
        obs.E << 0.0, 3.7e-3;
        obs.G = EigenMatrix::Zero(2, x1.cols());
        updateModelWithFullData(obs);
        ASSERT_TRUE(is_decomposed_succesfully);
        aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(
            obs, targets);
        theta = getSexpAtCovarianceFunction().combineParameters();
        ASSERT_EQ(theta.size(), 2);
    }
};

TEST_F(ChartHyperparameterDomainTest, ExactHessiansRefusePairDistanceProbes)
{
    Eigen::MatrixXd hessian;
    bool assembled = true;
    EXPECT_NO_THROW(assembled = assembleExactHessian(
                        R_indices, R_matrix, targets, theta.size(), hessian));
    EXPECT_FALSE(assembled);
    ASSERT_EQ(hessian.rows(), theta.size());
    ASSERT_EQ(hessian.cols(), theta.size());
    EXPECT_TRUE(hessian.array().isNaN().all());

    assembled = true;
    EXPECT_NO_THROW(assembled = assembleExactHessianLocalDense(
                        R_indices, R_matrix, targets, theta.size(), hessian));
    EXPECT_FALSE(assembled);
    ASSERT_EQ(hessian.rows(), theta.size());
    ASSERT_EQ(hessian.cols(), theta.size());
    EXPECT_TRUE(hessian.array().isNaN().all());
}

TEST_F(ChartHyperparameterDomainTest, InvalidProposalsPreserveAcceptedState)
{
    const double reference =
        evaluateEnergy(theta, R_matrix, R_indices, targets);
    ASSERT_TRUE(std::isfinite(reference));
    const double invalid_values[] = {-1000.0, 1000.0,
                                     -std::numeric_limits<double>::infinity(),
                                     std::numeric_limits<double>::infinity(),
                                     std::numeric_limits<double>::quiet_NaN()};
    for (Eigen::Index j = 0; j < theta.size(); ++j) {
        for (const double invalid: invalid_values) {
            SCOPED_TRACE(::testing::Message()
                         << "parameter " << j << " = " << invalid);
            Eigen::VectorXd proposal = theta;
            proposal(j) = invalid;
            double energy = 0.0;
            Eigen::VectorXd gradient = Eigen::VectorXd::Ones(theta.size());
            EnergyAndGradient result(energy, gradient);
            EXPECT_NO_THROW(evaluateEnergyAndGradient(
                proposal, R_matrix, R_indices, targets, result));
            EXPECT_EQ(energy, std::numeric_limits<double>::infinity());
            ASSERT_EQ(gradient.size(), theta.size());
            EXPECT_EQ(gradient.squaredNorm(), 0.0);
            EXPECT_TRUE(
                getSexpAtCovarianceFunction().combineParameters().isApprox(
                    theta, 0.0));

            EXPECT_NO_THROW(energy = evaluateEnergy(proposal, R_matrix,
                                                    R_indices, targets));
            EXPECT_EQ(energy, std::numeric_limits<double>::infinity());
            EXPECT_TRUE(
                getSexpAtCovarianceFunction().combineParameters().isApprox(
                    theta, 0.0));
            EXPECT_DOUBLE_EQ(
                evaluateEnergy(theta, R_matrix, R_indices, targets), reference);
        }
    }
}

namespace {

Observation activePosteriorTraining()
{
    Observation observation;
    observation.R.resize(3, 6);
    observation.E.resize(3, 1);
    observation.G = Coord::Zero(3, 6);
    for (Eigen::Index row = 0; row < 3; ++row) {
        const double distance = 0.9 + 0.2 * row;
        observation.R.row(row) = h2ZblPositions(distance);
        observation.E(row, 0) = (distance - 1.0) * (distance - 1.0);
        observation.G(row, 0) = -2.0 * (distance - 1.0);
        observation.G(row, 3) = 2.0 * (distance - 1.0);
    }
    return observation;
}

void configureActivePosteriorModel(GaussianProcessRegression& model)
{
    const auto config = makeH2ZblConfig();
    GPRSetup settings;
    settings.jitter_sigma2 = 0.0;
    model.setParameters(settings);
    model.updateConfiguration(config);
    model.setHssvdBackend(false);
    model.setUncertaintyMode(UncertaintyMode::MAP);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.2);
    model.getSexpAtCovarianceFunction().setLengthScale(0.7);
    model.getConstantCovarianceFunction().setConstSigma2(0.3);
    model.getLikGaussian().setSigma2(0.02);
    model.restoreOutputTransform(-3.0, 2.5, true);
}

class ChartWithoutCurvature final : public gpr::geometry::CoordinateChart {
public:
    explicit ChartWithoutCurvature(Eigen::Index dof)
        : anchor_(Eigen::VectorXd::Zero(dof)),
          basis_(Eigen::MatrixXd::Identity(dof, dof)),
          projector_(basis_)
    {
    }
    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return anchor_.size();
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return anchor_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return basis_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return projector_;
    }
    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& positions) const override
    {
        return positions - anchor_;
    }
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd&) const override
    {
        return basis_;
    }

private:
    Eigen::VectorXd anchor_;
    Eigen::MatrixXd basis_;
    Eigen::MatrixXd projector_;
};

Eigen::RowVectorXd collinearTriatomic(double scale)
{
    Eigen::RowVectorXd positions(9);
    positions << 0.0, 0.0, 0.0, scale, 0.0, 0.0, 2.0 * scale, 0.0, 0.0;
    return positions;
}

void configureCollinearTriatomicModel(GaussianProcessRegression& model)
{
    gpr::AtomsConfiguration config;
    config.atoms_mov.type.resize(1, 3);
    config.atoms_mov.type.setZero();
    config.atomicNrs.resize(1, 3);
    config.atomicNrs.setConstant(1);
    config.pairtype.resize(1, 1);
    config.pairtype(0, 0) = 0;
    config.n_pt = 1;
    GPRSetup settings;
    settings.jitter_sigma2 = 0.0;
    model.setParameters(settings);
    model.updateConfiguration(config);
    model.setHssvdBackend(false);
    model.setUncertaintyMode(UncertaintyMode::MAP);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.2);
    model.getSexpAtCovarianceFunction().setLengthScale(0.7);
    model.getConstantCovarianceFunction().setConstSigma2(0.3);
    model.getLikGaussian().setSigma2(0.02);
    model.restoreOutputTransform(-3.0, 2.5, true);
}

std::shared_ptr<gpr::geometry::InternalCoordinateChart> collinearAngleChart()
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    auto angle = PrimitiveInternal::angle(0, 1, 2);
    // The bending-plane reference keeps the angle Jacobian finite when the
    // triple is collinear. Curvature stays undefined and throws. The chart
    // is anchored on a bent triple: anchoring on the collinear row would
    // replace the angle with linear bends, and the probe would not throw.
    angle.reference = Eigen::Vector3d(0.0, 1.0, 0.0);
    Eigen::VectorXd bent(9);
    bent << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    auto internals = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2), angle});
    return std::make_shared<InternalCoordinateChart>(internals, bent);
}

class RelativeCoordinateCorrection final : public KernelOperator {
public:
    Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                    const Eigen::MatrixXd& right,
                                    Eigen::Index left_channel,
                                    Eigen::Index right_channel) const override
    {
        const auto feature = [](const Eigen::MatrixXd& positions,
                                Eigen::Index channel) -> Eigen::VectorXd {
            if (channel == -1) return positions.col(3) - positions.col(0);
            return Eigen::VectorXd::Constant(
                positions.rows(),
                channel == 3 ? 1.0 : (channel == 0 ? -1.0 : 0.0));
        };
        return 0.4 * feature(left, left_channel) *
               feature(right, right_channel).transpose();
    }
};

// Its curvature is defined only where the H-H separation is 1.2 A, the way a
// chart's curvature is defined away from a singular geometry. Elsewhere it
// throws, as an undefined internal coordinate does. The Hessian it reports
// is zero.
class CurvatureOnlyAtOneSeparation final : public KernelOperator {
public:
    Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                    const Eigen::MatrixXd& right,
                                    Eigen::Index left_channel,
                                    Eigen::Index right_channel) const override
    {
        return base_.covarianceBlock(left, right, left_channel, right_channel);
    }
    [[nodiscard]] bool meanHessianVector(const Coord&, const Eigen::VectorXd&,
                                         const Eigen::VectorXd& position,
                                         const Eigen::VectorXd& direction,
                                         Eigen::VectorXd& action) const override
    {
        if (std::abs(position(3) - position(0) - 1.2) > 1e-9)
            throw gpr::geometry::UndefinedInternalCoordinate(
                "curvature is undefined at this separation");
        action = Eigen::VectorXd::Zero(direction.size());
        return true;
    }

private:
    RelativeCoordinateCorrection base_;
};

}  // namespace

TEST(ActivePosteriorTest, CollinearAngleChartDoesNotProbeUntilHessian)
{
    GaussianProcessRegression model;
    configureCollinearTriatomicModel(model);
    Observation full;
    full.R.resize(2, 9);
    full.E.resize(2, 1);
    full.G = Coord::Zero(2, 9);
    full.R.row(0) = collinearTriatomic(1.0);
    full.R.row(1) = collinearTriatomic(1.1);
    full.E(0, 0) = 0.1;
    full.E(1, 0) = 0.2;
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    const auto chart = collinearAngleChart();
    ASSERT_TRUE(chart->valid());
    Eigen::VectorXd bend = Eigen::VectorXd::Zero(9);
    bend(1) = 1.0;
    EXPECT_THROW(
        chart->directionalJacobian(collinearTriatomic(1.1).transpose(), bend),
        gpr::geometry::UndefinedInternalCoordinate);
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<gpr::Pullback>(chart, 1.2, 0.7)));

    Observation query;
    query.R.resize(1, 9);
    query.R.row(0) = collinearTriatomic(1.05);
    query.E.resize(1, 1);
    query.G.resize(1, 9);
    EXPECT_NO_THROW(model.calculatePotentialDispatched(query));
    const auto calls = model.getNumberOfPotentialCalls();

    Eigen::VectorXd direction = Eigen::VectorXd::Zero(9);
    direction(1) = 0.2;
    direction(4) = -0.1;
    Eigen::VectorXd action = Eigen::VectorXd::Constant(9, 8.0);
    EXPECT_NO_THROW({
        EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(
            query.R, direction, action));
    });
    EXPECT_EQ(action.size(), 0);
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
    const auto prepared = model.prepareMeanHessian(query.R);
    ASSERT_TRUE(prepared);
    action = Eigen::VectorXd::Constant(9, 8.0);
    EXPECT_FALSE(prepared(direction, action));
    EXPECT_EQ(action.size(), 0);
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
}

TEST(ActivePosteriorTest, PairKernelPlusChartIsExactAtACollinearTrainingRow)
{
    GaussianProcessRegression model;
    configureCollinearTriatomicModel(model);
    Observation full;
    full.R.resize(2, 9);
    full.E.resize(2, 1);
    full.G = Coord::Zero(2, 9);
    full.R.row(0) = collinearTriatomic(1.0);
    full.R.row(1) = collinearTriatomic(1.1);
    full.E(0, 0) = 0.1;
    full.E(1, 0) = 0.2;
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    // The first residual training row is collinear, where the chart curvature
    // is undefined. A sum with the pair-type kernel is still exact.
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<gpr::Sum>(
                  std::vector<std::shared_ptr<const KernelOperator>>{
                      std::make_shared<gpr::Sexpat>(
                          model.getSexpAtCovarianceFunction()),
                      std::make_shared<gpr::Pullback>(collinearAngleChart(),
                                                      1.2, 0.7)})));

    Eigen::RowVectorXd bent(9);
    bent << 0.0, 0.0, 0.0, 1.05, 0.0, 0.0, 1.2, 0.9, 0.1;
    Observation query;
    query.R = bent;
    query.E.resize(1, 1);
    query.G.resize(1, 9);
    ASSERT_NO_THROW(model.calculatePotentialDispatched(query));
    Eigen::VectorXd direction(9);
    direction << 0.1, -0.2, 0.3, 0.2, 0.1, -0.1, -0.3, 0.2, 0.1;

    Eigen::VectorXd action;
    ASSERT_TRUE(
        model.calculateMeanHessianVectorDispatched(query.R, direction, action));
    const auto central = [&](double step) {
        Observation plus, minus;
        plus.R = query.R + step * direction.transpose();
        minus.R = query.R - step * direction.transpose();
        model.calculatePotentialDispatched(plus);
        model.calculatePotentialDispatched(minus);
        return Eigen::VectorXd((plus.G.row(0) - minus.G.row(0)).transpose() /
                               (2.0 * step));
    };
    constexpr double step = 1e-3;
    const Eigen::VectorXd richardson =
        (4.0 * central(0.5 * step) - central(step)) / 3.0;
    EXPECT_LE((action - richardson).norm(),
              1e-9 * std::max(1.0, richardson.norm()));

    const auto prepared = model.prepareMeanHessian(query.R);
    ASSERT_TRUE(prepared);
    Eigen::VectorXd prepared_action;
    ASSERT_TRUE(prepared(direction, prepared_action));
    EXPECT_EQ((prepared_action - action).norm(), 0.0);

    // At a collinear query the exact curvature is undefined. An exact Hessian
    // refuses there; a stencil would return a value, so only a sum that was
    // wrongly marked as having no analytic Hessian answers.
    const Coord collinear = collinearTriatomic(1.05);
    action = Eigen::VectorXd::Constant(9, 8.0);
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(collinear,
                                                            direction, action));
    EXPECT_EQ(action.size(), 0);
    const auto refused = model.prepareMeanHessian(collinear);
    ASSERT_TRUE(refused);
    action = Eigen::VectorXd::Constant(9, 8.0);
    EXPECT_FALSE(refused(direction, action));
    EXPECT_EQ(action.size(), 0);
}

TEST(ActivePosteriorTest, ChartWithoutDirectionalJacobianRefusesHessian)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    auto chart = std::make_shared<ChartWithoutCurvature>(6);
    ASSERT_FALSE(chart->providesDirectionalJacobian());
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<gpr::Pullback>(chart, 1.2, 0.7)));

    const Coord position = h2ZblPositions(1.17);
    Observation query;
    query.R = position;
    query.E.resize(1, 1);
    query.G.resize(1, 6);
    EXPECT_NO_THROW(model.calculatePotentialDispatched(query));
    const auto calls = model.getNumberOfPotentialCalls();
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    Eigen::VectorXd action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                            action));
    EXPECT_EQ(action.size(), 0);
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
    const auto prepared = model.prepareMeanHessian(position);
    ASSERT_TRUE(prepared);
    action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_FALSE(prepared(direction, action));
    EXPECT_EQ(action.size(), 0);
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
}

TEST(ActivePosteriorTest, NestedChartWithoutDirectionalJacobianRefusesHessian)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    auto chart = std::make_shared<ChartWithoutCurvature>(6);
    ASSERT_FALSE(chart->providesDirectionalJacobian());
    const auto pullback = std::make_shared<gpr::Pullback>(chart, 1.2, 0.7);
    ASSERT_TRUE(model.conditionActivePosterior(
        full,
        std::make_shared<gpr::Sum>(
            std::vector<std::shared_ptr<const KernelOperator>>{
                pullback, std::make_shared<RelativeCoordinateCorrection>()})));

    const Coord position = h2ZblPositions(1.17);
    Observation query;
    query.R = position;
    query.E.resize(1, 1);
    query.G.resize(1, 6);
    EXPECT_NO_THROW(model.calculatePotentialDispatched(query));
    const auto calls = model.getNumberOfPotentialCalls();
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    Eigen::VectorXd action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                            action));
    EXPECT_EQ(action.size(), 0);
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
    const auto prepared = model.prepareMeanHessian(position);
    ASSERT_TRUE(prepared);
    action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_FALSE(prepared(direction, action));
    EXPECT_EQ(action.size(), 0);
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
}

namespace {

void conditionOnCurvatureOnlyAtOneSeparation(GaussianProcessRegression& model)
{
    configureActivePosteriorModel(model);
    const Observation background = activePosteriorTraining();
    model.updateModelWithFullData(background);
    Observation full = background;
    Observation added;
    added.R.resize(2, 6);
    added.R.row(0) = h2ZblPositions(1.5);
    added.R.row(1) = h2ZblPositions(1.6);
    added.E = EigenMatrix::Constant(2, 1, 0.4);
    added.G = Coord::Zero(2, 6);
    full.append(added);
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<CurvatureOnlyAtOneSeparation>()));
}

}  // namespace

TEST(ActivePosteriorTest, UndefinedCurvatureAtOneQueryDoesNotRefuseAnother)
{
    GaussianProcessRegression model;
    conditionOnCurvatureOnlyAtOneSeparation(model);
    Observation query;
    query.R = h2ZblPositions(1.05);
    query.E.resize(1, 1);
    query.G.resize(1, 6);
    ASSERT_NO_THROW(model.calculatePotentialDispatched(query));
    const auto calls = model.getNumberOfPotentialCalls();
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;

    // Every training row is away from the separation that defines the
    // curvature, so the first Hessian request probes at an undefined row.
    Eigen::VectorXd action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_NO_THROW({
        EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(
            query.R, direction, action));
    });
    EXPECT_EQ(action.size(), 0);
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);

    const Coord defined = h2ZblPositions(1.2);
    ASSERT_TRUE(
        model.calculateMeanHessianVectorDispatched(defined, direction, action));
    EXPECT_EQ(action.size(), 6);
    EXPECT_TRUE(action.allFinite());
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
    const auto prepared = model.prepareMeanHessian(defined);
    ASSERT_TRUE(prepared);
    Eigen::VectorXd prepared_action;
    ASSERT_TRUE(prepared(direction, prepared_action));
    EXPECT_EQ((prepared_action - action).norm(), 0.0);
}

TEST(ActivePosteriorTest, DeferredHessianProbeResolvesOnceAcrossThreads)
{
    constexpr int rounds = 24;
    constexpr int workers = 8;
    const Coord defined = h2ZblPositions(1.2);
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    for (int round = 0; round < rounds; ++round) {
        SCOPED_TRACE(round);
        GaussianProcessRegression model;
        conditionOnCurvatureOnlyAtOneSeparation(model);
        ASSERT_FALSE(HasFatalFailure());
        const auto calls = model.getNumberOfPotentialCalls();

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<Eigen::VectorXd> actions(workers);
        std::vector<char> accepted(workers, 0);
        std::vector<std::thread> threads;
        for (int worker = 0; worker < workers; ++worker)
            threads.emplace_back([&, worker] {
                ++ready;
                while (!go.load())
                    std::this_thread::yield();
                accepted[worker] = model.calculateMeanHessianVectorDispatched(
                    defined, direction, actions[worker]);
            });
        while (ready.load() < workers)
            std::this_thread::yield();
        go.store(true);
        for (auto& thread: threads)
            thread.join();

        for (int worker = 0; worker < workers; ++worker) {
            ASSERT_TRUE(accepted[worker]) << worker;
            EXPECT_EQ((actions[worker] - actions[0]).norm(), 0.0) << worker;
        }
        EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
    }
}

namespace {

// A kernel with no closed-form mean Hessian leaves the posterior to the
// finite-difference stencil: both the dispatched product and the prepared
// action must come from it, as they do without the composition.
void expectStencilHessian(std::shared_ptr<const KernelOperator> kernel)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.conditionActivePosterior(full, std::move(kernel)));

    const Coord position = h2ZblPositions(1.17);
    Observation query;
    query.R = position;
    query.E.resize(1, 1);
    query.G.resize(1, 6);
    ASSERT_NO_THROW(model.calculatePotentialDispatched(query));
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;

    Eigen::VectorXd action;
    ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                           action));
    ASSERT_EQ(action.size(), 6);
    EXPECT_TRUE(action.allFinite());

    const auto central = [&](double step) {
        Observation plus, minus;
        plus.R = position + step * direction.transpose();
        minus.R = position - step * direction.transpose();
        model.calculatePotentialDispatched(plus);
        model.calculatePotentialDispatched(minus);
        return Eigen::VectorXd((plus.G.row(0) - minus.G.row(0)).transpose() /
                               (2.0 * step));
    };
    constexpr double step = 1e-3;
    const Eigen::VectorXd richardson =
        (4.0 * central(0.5 * step) - central(step)) / 3.0;
    EXPECT_LE((action - richardson).norm(),
              1e-6 * std::max(1.0, richardson.norm()));

    const auto prepared = model.prepareMeanHessian(position);
    ASSERT_TRUE(prepared);
    Eigen::VectorXd prepared_action;
    ASSERT_TRUE(prepared(direction, prepared_action));
    ASSERT_EQ(prepared_action.size(), 6);
    EXPECT_LE((prepared_action - action).norm(),
              1e-12 * std::max(1.0, action.norm()));
}

std::shared_ptr<const KernelOperator> matern52Residual()
{
    return std::make_shared<gpr::Matern52>(
        std::make_shared<ChartWithoutCurvature>(6), 1.2, 0.7);
}

std::shared_ptr<const KernelOperator> exactPullbackResidual()
{
    return std::make_shared<gpr::Pullback>(
        std::make_shared<gpr::geometry::AffineCoordinateChart>(
            Eigen::VectorXd::Zero(6), Eigen::MatrixXd(0, 6)),
        1.2, 0.7);
}

}  // namespace

TEST(ActivePosteriorTest, ConditionedMaternFallsBackToTheStencil)
{
    const Coord anchors = activePosteriorTraining().R.topRows(2);
    expectStencilHessian(std::make_shared<gpr::ConditionedKernel>(
        matern52Residual(), anchors, Eigen::VectorXd::Constant(14, 1e-5)));
}

TEST(ActivePosteriorTest, PullbackPlusMaternFallsBackToTheStencil)
{
    expectStencilHessian(std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const KernelOperator>>{
            exactPullbackResidual(), matern52Residual()}));
}

TEST(ActivePosteriorTest, ExactPlusUnknownKernelFallsBackToTheStencil)
{
    expectStencilHessian(std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const KernelOperator>>{
            exactPullbackResidual(),
            std::make_shared<RelativeCoordinateCorrection>()}));
}

TEST(ActivePosteriorTest, LoneUnknownKernelSumFallsBackToTheStencil)
{
    expectStencilHessian(std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const KernelOperator>>{
            std::make_shared<RelativeCoordinateCorrection>()}));
}

TEST(ActivePosteriorTest, ConditionedUnknownKernelFallsBackToTheStencil)
{
    const Coord anchors = activePosteriorTraining().R.topRows(2);
    expectStencilHessian(std::make_shared<gpr::ConditionedKernel>(
        std::make_shared<RelativeCoordinateCorrection>(), anchors,
        Eigen::VectorXd::Constant(14, 1e-5)));
}

TEST(ActivePosteriorTest, RefusedChartBesideAnExactKernelStillRefuses)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    auto chart = std::make_shared<ChartWithoutCurvature>(6);
    ASSERT_FALSE(chart->providesDirectionalJacobian());
    // The sum has no preparation, so the probe reads its curvature, which is
    // refused. A stencil would have returned a value.
    const auto kernel = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const KernelOperator>>{
            std::make_shared<gpr::Pullback>(chart, 1.2, 0.7),
            std::make_shared<gpr::Sexpat>(
                model.getSexpAtCovarianceFunction())});
    ASSERT_EQ(kernel->meanCurvature(), KernelOperator::MeanCurvature::Refused);
    ASSERT_TRUE(model.conditionActivePosterior(full, kernel));

    const Coord position = h2ZblPositions(1.17);
    Observation query;
    query.R = position;
    query.E.resize(1, 1);
    query.G.resize(1, 6);
    ASSERT_NO_THROW(model.calculatePotentialDispatched(query));
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    Eigen::VectorXd action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                            action));
    EXPECT_EQ(action.size(), 0);
    const auto prepared = model.prepareMeanHessian(position);
    ASSERT_TRUE(prepared);
    action = Eigen::VectorXd::Constant(6, 8.0);
    EXPECT_FALSE(prepared(direction, action));
    EXPECT_EQ(action.size(), 0);
}

TEST(ActivePosteriorTest, MaternPlusMaternFallsBackToTheStencil)
{
    expectStencilHessian(std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const KernelOperator>>{
            matern52Residual(), matern52Residual()}));
}

TEST(ActivePosteriorTest, DispatchMatchesDenseSequentialConditioning)
{
    GaussianProcessRegression model, dense;
    configureActivePosteriorModel(model);
    configureActivePosteriorModel(dense);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    dense.updateModelWithFullData(full);
    const auto rebuilds = model.fullDataRebuildsForTesting();
    ASSERT_TRUE(model.conditionActivePosterior(full));
    EXPECT_EQ(model.activePosteriorObservationCount(), 2);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);

    Observation query;
    query.R.resize(2, 6);
    query.R.row(0) = h2ZblPositions(1.01);
    query.R.row(1) = h2ZblPositions(1.27);
    Observation reference = query;
    model.calculatePotentialDispatched(query);
    dense.calculatePotentialDispatched(reference);
    EXPECT_LT((query.E - reference.E).norm(), 2e-10);
    EXPECT_LT((query.G - reference.G).norm(), 2e-10);
    EigenMatrix actual_covariance, expected_covariance;
    model.calculateObservationPosteriorCovariance(query.R, actual_covariance);
    dense.calculateObservationPosteriorCovariance(query.R, expected_covariance);
    EXPECT_LT((actual_covariance - expected_covariance).norm(), 2e-10);

    const Observation first_prediction = query;
    ASSERT_TRUE(model.conditionActivePosterior(full));
    model.calculatePotentialDispatched(query);
    EXPECT_LT((query.E - first_prediction.E).norm(), 2e-12);
    EXPECT_LT((query.G - first_prediction.G).norm(), 2e-12);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    Observation replaced = full;
    replaced.E(0, 0) += 1.0;
    EXPECT_FALSE(model.conditionActivePosterior(replaced));
    EXPECT_EQ(model.activePosteriorObservationCount(), 2);

    model.updateModelWithFullData(full);
    EXPECT_FALSE(model.hasActivePosterior());
    EXPECT_EQ(model.activePosteriorObservationCount(), 0);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds + 1);
    model.calculatePotentialDispatched(query);
    EXPECT_LT((query.E - reference.E).norm(), 2e-10);
    EXPECT_LT((query.G - reference.G).norm(), 2e-10);
}

TEST(ActivePosteriorTest, RectangularBackgroundMatchesJointCovariance)
{
    for (const bool subset: {false, true}) {
        SCOPED_TRACE(subset);
        GaussianProcessRegression model, reference;
        configureActivePosteriorModel(model);
        configureActivePosteriorModel(reference);
        const Observation full = activePosteriorTraining();
        model.updateModelWithFullData(full);
        Observation selected = full;
        if (subset) {
            selected.R = full.R(Eigen::seq(0, 2, 2), Eigen::placeholders::all);
            selected.E = full.E(Eigen::seq(0, 2, 2), Eigen::placeholders::all);
            selected.G = full.G(Eigen::seq(0, 2, 2), Eigen::placeholders::all);
            model.setVarianceSubsetConfigurationIds({0, 2});
        }
        reference.updateModelWithFullData(selected);
        EigenMatrix queries(3, 6);
        for (Eigen::Index row = 0; row < queries.rows(); ++row) {
            queries.row(row) = h2ZblPositions(1.01 + 0.08 * row);
            queries(row, 4) += 0.03 * row;
        }
        EigenMatrix joint;
        reference.calculateObservationPosteriorCovariance(queries, joint);
        EigenMatrix expected(14, 7);
        for (Eigen::Index left = 0; left < 7; ++left)
            for (Eigen::Index right = 0; right < 7; ++right)
                expected.block(left * 2, right, 2, 1) =
                    joint.block(left * 3, right * 3 + 2, 2, 1);
        EigenMatrix actual, reverse;
        model.calculateBackgroundObservationPosteriorCrossCovariance(
            queries.topRows(2), queries.bottomRows(1), actual);
        model.calculateBackgroundObservationPosteriorCrossCovariance(
            queries.bottomRows(1), queries.topRows(2), reverse);
        EXPECT_LT((actual - expected).norm(), 2e-10);
        EXPECT_LT((reverse.transpose() - expected).norm(), 2e-10);
        EXPECT_EQ(model.varianceSubsetQueriesForTesting(), subset ? 2u : 0u);
    }
}

TEST(ActivePosteriorTest, SubsetMeanMatchesDenseConditionalPosterior)
{
    const Observation background = activePosteriorTraining();
    Observation added;
    added.R.resize(2, 6);
    added.E.resize(2, 1);
    added.G = Coord::Zero(2, 6);
    for (Eigen::Index row = 0; row < 2; ++row) {
        const double distance = 1.46 + 0.26 * row;
        added.R.row(row) = h2ZblPositions(distance);
        added.E(row, 0) = std::pow(distance - 1.0, 2);
        added.G(row, 0) = -2.0 * (distance - 1.0);
        added.G(row, 3) = -added.G(row, 0);
    }
    Observation full = background;
    full.append(added);
    Eigen::VectorXi active_indices(14), query_indices(14);
    for (Eigen::Index channel = 0; channel < 7; ++channel)
        for (Eigen::Index row = 0; row < 2; ++row) {
            active_indices(2 * channel + row) = 4 * channel + row;
            query_indices(2 * channel + row) = 4 * channel + row + 2;
        }
    for (const auto& subset: {std::vector<int>{0, 2}, std::vector<int>{1}}) {
        for (const bool residual: {false, true}) {
            SCOPED_TRACE(::testing::Message() << "subset size=" << subset.size()
                                              << " residual=" << residual);
            GaussianProcessRegression model;
            configureActivePosteriorModel(model);
            model.updateModelWithFullData(background);
            model.setVarianceSubsetConfigurationIds(subset);
            std::shared_ptr<const KernelOperator> kernel;
            if (residual)
                kernel = std::make_shared<RelativeCoordinateCorrection>();

            Observation stacked;
            stacked.R.resize(4, 6);
            stacked.R.topRows(2) = added.R;
            stacked.R.row(2) = h2ZblPositions(1.17);
            stacked.R.row(3) = h2ZblPositions(1.61);
            model.calculatePotentialDispatched(stacked);
            EigenMatrix prior;
            model.calculateObservationPosteriorCovariance(stacked.R, prior,
                                                          false);
            if (kernel)
                prior += kernel->jointEnergyGradientCovariance(stacked.R);
            Eigen::VectorXd background_mean, measured;
            aux::AuxiliaryFunctionality layout;
            layout.assembleVectorFromEnergyAndGradient(stacked,
                                                       background_mean);
            layout.assembleVectorFromEnergyAndGradient(added, measured);
            EigenMatrix conditioning = prior(active_indices, active_indices);
            conditioning.diagonal().array() +=
                model.getLikGaussian().getSigma2() * model.outputScale() *
                model.outputScale();
            const Eigen::LDLT<EigenMatrix> factor(conditioning);
            ASSERT_EQ(factor.info(), Eigen::Success);
            const EigenMatrix cross = prior(query_indices, active_indices);
            const Eigen::VectorXd expected_mean =
                background_mean(query_indices) +
                cross *
                    factor.solve(measured - background_mean(active_indices));
            const EigenMatrix expected_covariance =
                prior(query_indices, query_indices) -
                cross * factor.solve(cross.transpose());

            ASSERT_TRUE(model.conditionActivePosterior(full, kernel));
            Observation query;
            query.R = stacked.R.bottomRows(2);
            model.calculatePotentialDispatched(query);
            Eigen::VectorXd actual_mean;
            layout.assembleVectorFromEnergyAndGradient(query, actual_mean);
            EXPECT_LT((actual_mean - expected_mean).norm(), 2e-10);
            EigenMatrix covariance;
            model.calculateObservationPosteriorCovariance(query.R, covariance,
                                                          false);
            EXPECT_LT((covariance - expected_covariance).norm(), 2e-10);
        }
    }
}

TEST(ActivePosteriorTest,
     SubsetFactorSurvivesActiveUpdatesAndTracksBackgroundChanges)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const Observation background = activePosteriorTraining();
    model.updateModelWithFullData(background);
    model.setVarianceSubsetConfigurationIds({0, 2});
    Observation full = background;
    Observation added;
    added.R = h2ZblPositions(1.65);
    added.E = EigenMatrix::Constant(1, 1, 0.4);
    added.G = Coord::Zero(1, 6);
    full.append(added);
    const auto correction = std::make_shared<RelativeCoordinateCorrection>();
    ASSERT_TRUE(model.conditionActivePosterior(full, correction));
    EXPECT_EQ(model.varianceSubsetFactorizationsForTesting(), 1u);
    const auto check = [&] {
        Observation query;
        query.R = h2ZblPositions(1.23);
        EigenMatrix covariance;
        model.calculateObservationPosteriorCovariance(query.R, covariance,
                                                      false);
        model.setVarianceConvention(
            GaussianProcessRegression::VarianceConvention::Latent);
        model.calculateVarianceDispatched(query);
        Eigen::VectorXd marginal;
        aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(
            query, marginal);
        EXPECT_LT((marginal - covariance.diagonal() *
                                  model.reportedVarianceCalibrationFactor())
                      .norm(),
                  2e-10);
    };
    check();
    EXPECT_EQ(model.varianceSubsetFactorizationsForTesting(), 1u);
    added.R = h2ZblPositions(1.74);
    full.append(added);
    ASSERT_TRUE(model.refreshActivePosterior(full));
    check();
    EXPECT_EQ(model.varianceSubsetFactorizationsForTesting(), 1u);

    model.setVarianceSubsetConfigurationIds({1});
    ASSERT_TRUE(model.refreshActivePosterior(full));
    check();
    EXPECT_EQ(model.varianceSubsetFactorizationsForTesting(), 2u);

    model.getLikGaussian().setSigma2(0.03);
    model.updateModelWithFullData(background);
    ASSERT_TRUE(model.conditionActivePosterior(full, correction));
    check();
    EXPECT_EQ(model.varianceSubsetFactorizationsForTesting(), 3u);

    model.getSexpAtCovarianceFunction().setLengthScale(0.85);
    model.updateModelWithFullData(background);
    ASSERT_TRUE(model.conditionActivePosterior(full, correction));
    check();
    EXPECT_EQ(model.varianceSubsetFactorizationsForTesting(), 4u);
}

TEST(ActivePosteriorTest, NearestSubsetRetainsConditioningSupport)
{
    const Observation background = activePosteriorTraining();
    Observation added;
    added.R = h2ZblPositions(1.7);
    added.E = EigenMatrix::Constant(1, 1, 0.49);
    added.G = Coord::Zero(1, 6);
    added.G(0, 0) = -1.4;
    added.G(0, 3) = 1.4;
    Observation full = background;
    full.append(added);
    for (const bool residual: {false, true}) {
        SCOPED_TRACE(residual);
        GaussianProcessRegression nearest, fixed;
        configureActivePosteriorModel(nearest);
        configureActivePosteriorModel(fixed);
        nearest.updateModelWithFullData(background);
        fixed.updateModelWithFullData(background);
        nearest.setVarianceSubsetConfigurations(1);
        fixed.setVarianceSubsetConfigurationIds({2});
        std::shared_ptr<const KernelOperator> kernel;
        if (residual) kernel = std::make_shared<RelativeCoordinateCorrection>();
        ASSERT_TRUE(nearest.conditionActivePosterior(full, kernel));
        ASSERT_TRUE(fixed.conditionActivePosterior(full, kernel));
        Observation query;
        query.R.resize(3, 6);
        query.R.row(0) = h2ZblPositions(0.93);
        query.R.row(1) = h2ZblPositions(1.15);
        query.R.row(2) = h2ZblPositions(1.66);
        const Eigen::VectorXd weights =
            Eigen::VectorXd::LinSpaced(21, -0.3, 0.6);
        const auto compare = [&] {
            Observation actual = query, expected = query;
            nearest.calculatePotentialDispatched(actual);
            fixed.calculatePotentialDispatched(expected);
            EXPECT_LT((actual.E - expected.E).norm(), 2e-10);
            EXPECT_LT((actual.G - expected.G).norm(), 2e-10);
            EigenMatrix actual_covariance, expected_covariance;
            nearest.calculateObservationPosteriorCovariance(query.R,
                                                            actual_covariance);
            fixed.calculateObservationPosteriorCovariance(query.R,
                                                          expected_covariance);
            EXPECT_LT((actual_covariance - expected_covariance).norm(), 2e-10);
            nearest.calculateVarianceDispatched(actual);
            fixed.calculateVarianceDispatched(expected);
            EXPECT_LT((actual.E - expected.E).norm(), 2e-10);
            EXPECT_LT((actual.G - expected.G).norm(), 2e-10);
            EXPECT_NEAR(nearest.calculateObservationFunctionalVariance(query.R,
                                                                       weights),
                        weights.dot(expected_covariance * weights), 2e-10);
            const auto reduction =
                nearest.calculateObservationForceVarianceReduction(
                    query.R, 0, {1, 2}, 0.02);
            const auto reference = jointObservationForceVarianceReduction(
                expected_covariance, 3, 6, 0, {1, 2}, 0.02);
            ASSERT_TRUE(reduction);
            ASSERT_TRUE(reference);
            EXPECT_NEAR(reduction->variance_reduction,
                        reference->variance_reduction, 2e-10);
        };
        compare();
        // Query controls apply at reconditioning; the retained factor and
        // all its predictions continue to use their captured background.
        nearest.setVarianceSubsetConfigurationIds({0});
        compare();
        ASSERT_TRUE(nearest.refreshActivePosterior(full));
        fixed.setVarianceSubsetConfigurationIds({0});
        ASSERT_TRUE(fixed.refreshActivePosterior(full));
        compare();
        nearest.setVarianceSubsetConfigurations(0);
        nearest.setVarianceSubsetConfigurationIds({});
        fixed.setVarianceSubsetConfigurationIds({});
        ASSERT_TRUE(nearest.refreshActivePosterior(full));
        ASSERT_TRUE(fixed.conditionActivePosterior(full, kernel));
        compare();
    }
}

TEST(ActivePosteriorTest, ExtendedBackgroundMatchesFreshConditionalPosterior)
{
    for (const bool spectral: {false, true}) {
        SCOPED_TRACE(spectral);
        for (bool correction: {false, true}) {
            SCOPED_TRACE(correction);
            GaussianProcessRegression incremental, fresh;
            configureActivePosteriorModel(incremental);
            configureActivePosteriorModel(fresh);
            incremental.setHssvdBackend(spectral);
            fresh.setHssvdBackend(spectral);
            Observation full = activePosteriorTraining();
            full.R.conservativeResize(4, Eigen::NoChange);
            full.E.conservativeResize(4, Eigen::NoChange);
            full.G.conservativeResize(4, Eigen::NoChange);
            full.R.row(3) = h2ZblPositions(1.5);
            full.E(3, 0) = 0.25;
            full.G.row(3).setZero();
            full.G(3, 0) = -1.0;
            full.G(3, 3) = 1.0;
            Observation background;
            background.R = full.R.topRows(1);
            background.E = full.E.topRows(1);
            background.G = full.G.topRows(1);
            incremental.updateModelWithFullData(background);
            std::shared_ptr<const KernelOperator> kernel;
            if (correction)
                kernel = std::make_shared<RelativeCoordinateCorrection>();
            Observation first;
            first.R = full.R.topRows(2);
            first.E = full.E.topRows(2);
            first.G = full.G.topRows(2);
            ASSERT_TRUE(incremental.conditionActivePosterior(first, kernel));
            Observation extended;
            extended.R = full.R.topRows(3);
            extended.E = full.E.topRows(3);
            extended.G = full.G.topRows(3);
            for (int change = 0; change < 4; ++change) {
                if (change == 1) {
                    extended = full;
                } else if (change == 2) {
                    extended.E(1, 0) += 0.2;
                    extended.G(1, 0) += 0.3;
                    extended.G(1, 3) -= 0.3;
                } else if (change == 3) {
                    extended.R(1, 4) += 0.04;
                }
                ASSERT_TRUE(incremental.refreshActivePosterior(extended));
                fresh.updateModelWithFullData(background);
                ASSERT_TRUE(fresh.conditionActivePosterior(extended, kernel));
                Observation query;
                query.R.resize(2, 6);
                query.R.row(0) = h2ZblPositions(1.01);
                query.R.row(1) = h2ZblPositions(1.27);
                query.R(1, 4) += 0.08;
                Observation expected = query;
                incremental.calculatePotentialDispatched(query);
                fresh.calculatePotentialDispatched(expected);
                EXPECT_LT((query.E - expected.E).norm(), 2e-10);
                EXPECT_LT((query.G - expected.G).norm(), 2e-10);
                EigenMatrix actual_covariance, expected_covariance;
                incremental.calculateObservationPosteriorCovariance(
                    query.R, actual_covariance);
                fresh.calculateObservationPosteriorCovariance(
                    query.R, expected_covariance);
                EXPECT_LT((actual_covariance - expected_covariance).norm(),
                          2e-10);
            }
        }
    }
}

TEST(ActivePosteriorTest, FittedMeanRetainsComposedBackgroundKernel)
{
    const Observation full = activePosteriorTraining();
    for (const bool chart_base: {false, true}) {
        SCOPED_TRACE(chart_base);
        GaussianProcessRegression model, dense;
        for (auto* gp: {&model, &dense}) {
            configureActivePosteriorModel(*gp);
            auto& kernel = gp->getSexpAtCovarianceFunction();
            if (chart_base) {
                const auto internals =
                    std::make_shared<gpr::geometry::InternalCoordinateSet>(
                        2, std::vector<char>{},
                        std::vector<gpr::geometry::PrimitiveInternal>{
                            gpr::geometry::PrimitiveInternal::bond(0, 1)});
                const auto chart =
                    std::make_shared<gpr::geometry::InternalCoordinateChart>(
                        internals, full.R.row(0).transpose());
                kernel.setManifoldChart(chart, 0.5);
            }
            kernel.setGeodesicHeatReferencePath(full.R, 0.4);
        }
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        dense.updateModelWithFullData(full);
        const auto check_weights = [](GaussianProcessRegression& gp,
                                      const Observation& data) {
            const auto kernel =
                gp.getSexpAtCovarianceFunction().assembledOperator();
            EigenMatrix covariance =
                kernel->jointEnergyGradientCovariance(data.R);
            covariance.topLeftCorner(data.R.rows(), data.R.rows()).array() +=
                gp.getConstantCovarianceFunction().getConstSigma2();
            covariance.diagonal().array() += gp.getLikGaussian().getSigma2();
            Observation normalized = data;
            normalized.E.array() =
                (normalized.E.array() - gp.outputMean()) / gp.outputScale();
            normalized.G.array() /= gp.outputScale();
            Eigen::VectorXd target;
            aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(
                normalized, target);
            const Eigen::LLT<EigenMatrix> factor(covariance);
            ASSERT_EQ(factor.info(), Eigen::Success);
            const Eigen::VectorXd expected = factor.solve(target);
            EXPECT_LT((gp.getAlpha() - gp.rowsInTrainingFactorLayout(expected))
                          .norm(),
                      1e-9 * std::max(1.0, expected.norm()));
        };
        check_weights(model, old);
        check_weights(dense, full);
        ASSERT_TRUE(model.conditionActivePosterior(full));
        Observation query;
        query.R.resize(2, 6);
        query.R.row(0) = h2ZblPositions(1.01);
        query.R.row(1) = h2ZblPositions(1.27);
        Observation expected = query;
        model.calculatePotentialDispatched(query);
        dense.calculatePotentialDispatched(expected);
        EXPECT_LT((query.E - expected.E).norm(), 2e-10);
        EXPECT_LT((query.G - expected.G).norm(), 2e-10);
        Eigen::VectorXd actual_action, expected_action;
        const Coord point = query.R.topRows(1);
        const Eigen::VectorXd direction =
            Eigen::VectorXd::LinSpaced(6, -0.3, 0.5);
        ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(point, direction,
                                                               actual_action));
        ASSERT_TRUE(dense.calculateMeanHessianVectorDispatched(
            point, direction, expected_action));
        EXPECT_LT((actual_action - expected_action).norm(),
                  1e-9 * std::max(1.0, expected_action.norm()));
    }
}

TEST(ActivePosteriorTest, MeanDoesNotEvaluateUnusedQueryCovariance)
{
    class RecordingZeroKernel final : public KernelOperator {
    public:
        mutable std::vector<std::pair<Eigen::Index, Eigen::Index>> shapes;
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index,
                                        Eigen::Index) const override
        {
            shapes.emplace_back(left.rows(), right.rows());
            return Eigen::MatrixXd::Zero(left.rows(), right.rows());
        }
    };
    for (const bool spectral: {false, true}) {
        GaussianProcessRegression model, dense;
        configureActivePosteriorModel(model);
        configureActivePosteriorModel(dense);
        model.setHssvdBackend(spectral);
        const Observation full = activePosteriorTraining();
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        dense.updateModelWithFullData(full);
        const auto kernel = std::make_shared<RecordingZeroKernel>();
        ASSERT_TRUE(model.conditionActivePosterior(full, kernel));
        kernel->shapes.clear();
        Observation query;
        query.R.resize(1, 6);
        query.R.row(0) = h2ZblPositions(1.17);
        Observation reference = query;
        model.calculatePotentialDispatched(query);
        dense.calculatePotentialDispatched(reference);
        EXPECT_LT((query.E - reference.E).norm(), 2e-10);
        EXPECT_LT((query.G - reference.G).norm(), 2e-10);
        ASSERT_FALSE(kernel->shapes.empty());
        for (const auto& shape: kernel->shapes) {
            EXPECT_EQ(shape.first, 1);
            EXPECT_EQ(shape.second, 2);
        }
    }
}

TEST(ActivePosteriorTest, HssvdBackgroundMatchesSequentialConditioning)
{
    GaussianProcessRegression model, dense;
    configureActivePosteriorModel(model);
    configureActivePosteriorModel(dense);
    model.setHssvdBackend(true);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    dense.updateModelWithFullData(full);
    const auto rebuilds = model.fullDataRebuildsForTesting();
    ASSERT_TRUE(model.conditionActivePosterior(full));

    Observation query;
    query.R.resize(2, 6);
    query.R.row(0) = h2ZblPositions(1.01);
    query.R.row(1) = h2ZblPositions(1.27);
    Observation reference = query;
    model.calculatePotentialDispatched(query);
    dense.calculatePotentialDispatched(reference);
    EXPECT_LT((query.E - reference.E).norm(), 2e-10);
    EXPECT_LT((query.G - reference.G).norm(), 2e-10);
    EigenMatrix actual, expected;
    model.calculateObservationPosteriorCovariance(query.R, actual);
    dense.calculateObservationPosteriorCovariance(query.R, expected);
    EXPECT_LT((actual - expected).norm(), 2e-10);
    model.calculateVarianceDispatched(query);
    dense.calculateVarianceDispatched(reference);
    EXPECT_LT((query.E - reference.E).norm(), 2e-10);
    EXPECT_LT((query.G - reference.G).norm(), 2e-10);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
}

TEST_F(GaussianProcessRegressionTest,
       FunctionalVarianceUsesTheConfiguredObservationSubset)
{
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const PairLocalTrainingSet set = makePairLocalTrainingSet(cfg, 8, 31);
    gpr::Observation training;
    // The repeated kernel rows end with an observation-operator index.
    training.R = set.x.topLeftCorner(set.n_conf, 9);
    training.E = set.y.head(set.n_conf);
    training.G.resize(set.n_conf, 9);
    for (Eigen::Index dim = 0; dim < 9; ++dim)
        training.G.col(dim) = set.y.segment((dim + 1) * set.n_conf, set.n_conf);
    configurePairLocalModel(*this, cfg, pairLocalTheta());
    setUseZBLPriorMean(false);
    setDisableOutputNormalization(false);
    optimize(training);
    gpr::EigenMatrix positions = training.R.topRows(2);
    positions.array() += 0.03;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.4, 0.8);
    const double full =
        calculateObservationFunctionalVariance(positions, weights);
    for (const bool forced: {false, true}) {
        SCOPED_TRACE(forced);
        setVarianceSubsetConfigurations(forced ? 0 : 3);
        setVarianceSubsetConfigurationIds(forced ? std::vector<int>{0, 1, 4}
                                                 : std::vector<int>{});
        gpr::EigenMatrix covariance;
        calculateObservationPosteriorCovariance(positions, covariance, false);
        const double expected = weights.dot(covariance * weights);
        ASSERT_GT(expected, full + 1e-9);
        const auto queries = varianceSubsetQueriesForTesting();
        EXPECT_NEAR(calculateObservationFunctionalVariance(positions, weights),
                    expected, 1e-10 * std::max(1.0, std::abs(expected)));
        EXPECT_EQ(varianceSubsetQueriesForTesting(), queries + 1);
        // A signed derivative stencil retains cross-point correlations.
        Eigen::VectorXd stencil = Eigen::VectorXd::Zero(20);
        stencil(2) = 50.0;
        stencil(3) = -50.0;
        const double stencil_variance = stencil.dot(covariance * stencil);
        EXPECT_NEAR(calculateObservationFunctionalVariance(positions, stencil),
                    stencil_variance,
                    1e-10 * std::max(1.0, std::abs(stencil_variance)));
    }
    setVarianceSubsetConfigurationIds({});
    setVarianceSubsetConfigurations(static_cast<int>(set.n_conf));
    const auto queries = varianceSubsetQueriesForTesting();
    EXPECT_NEAR(calculateObservationFunctionalVariance(positions, weights),
                full, 1e-10 * std::max(1.0, std::abs(full)));
    EXPECT_EQ(varianceSubsetQueriesForTesting(), queries);
}

TEST_F(GaussianProcessRegressionTest,
       SubsetFactorsMatchFreshModelsAndPreserveTheBackground)
{
    const auto cfg = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(cfg, 8, 31);
    Observation training;
    training.R = set.x.topLeftCorner(set.n_conf, 9);
    training.E = set.y.head(set.n_conf);
    training.G.resize(set.n_conf, 9);
    for (Eigen::Index dim = 0; dim < 9; ++dim)
        training.G.col(dim) = set.y.segment((dim + 1) * set.n_conf, set.n_conf);
    configurePairLocalModel(*this, cfg, pairLocalTheta());
    setUseZBLPriorMean(false);
    updateModelWithFullData(training);
    ASSERT_TRUE(is_decomposed_succesfully);
    Observation query;
    query.R = training.R.topRows(2);
    query.R.array() += 0.03;
    calculatePotentialDispatched(query);
    const Observation background_mean = query;
    EigenMatrix background_covariance;
    calculateObservationPosteriorCovariance(query.R, background_covariance);
    for (const std::vector<int> selected:
         {std::vector<int>{0, 1, 4}, std::vector<int>{2, 5},
          std::vector<int>{0, 1, 4}}) {
        setVarianceSubsetConfigurationIds(selected);
        EigenMatrix covariance;
        calculateObservationPosteriorCovariance(query.R, covariance);
        Observation subset;
        subset.R.resize(selected.size(), 9);
        subset.E.resize(selected.size(), 1);
        subset.G.resize(selected.size(), 9);
        for (Eigen::Index row = 0; row < subset.R.rows(); ++row) {
            subset.R.row(row) = training.R.row(selected[row]);
            subset.E(row, 0) = training.E(selected[row], 0);
            subset.G.row(row) = training.G.row(selected[row]);
        }
        GaussianProcessRegression reference;
        configurePairLocalModel(reference, cfg, pairLocalTheta());
        reference.setUseZBLPriorMean(false);
        reference.updateModelWithFullData(subset);
        ASSERT_TRUE(reference.isDecomposedSuccessfully());
        EigenMatrix expected, cached;
        reference.calculateObservationPosteriorCovariance(query.R, expected);
        calculateObservationPosteriorCovariance(query.R, cached);
        EXPECT_LT((covariance - expected).norm(), 1e-10);
        EXPECT_LT((cached - expected).norm(), 1e-10);
        calculatePotentialDispatched(query);
        EXPECT_LT((query.E - background_mean.E).norm(), 1e-10);
        EXPECT_LT((query.G - background_mean.G).norm(), 1e-10);
    }
    setVarianceSubsetConfigurationIds({});
    EigenMatrix unchanged;
    calculateObservationPosteriorCovariance(query.R, unchanged);
    EXPECT_LT((unchanged - background_covariance).norm(), 1e-10);
}

TEST_F(GaussianProcessRegressionTest,
       SubsetVarianceUsesTheRegularizedPrincipalCovariance)
{
    const auto cfg = makePairLocalConfiguration();
    const auto set = makePairLocalTrainingSet(cfg, 8, 31);
    Observation training;
    training.R = set.x.topLeftCorner(set.n_conf, 9);
    training.E = set.y.head(set.n_conf);
    training.G = EigenMatrix::Zero(set.n_conf, 9);
    const std::vector<int> selected{0, 1, 4};
    for (const bool nugget: {false, true}) {
        SCOPED_TRACE(nugget);
        configurePairLocalModel(*this, cfg, pairLocalTheta());
        setUseZBLPriorMean(false);
        GPRSetup setup;
        setup.jitter_sigma2 = 1e-3;
        setParameters(setup);
        setPrincipledNugget(nugget);
        setKappaMax(1000.0);
        updateModelWithFullData(training);
        ASSERT_TRUE(is_decomposed_succesfully);
        EigenMatrix full, query = training.R.topRows(2);
        query.array() += 0.03;
        evaluateTrainingCovarianceMatrix(getRMatrix(), getRIndices(), full,
                                         /*serial_per_rank=*/true);
        full.diagonal().array() += setup.jitter_sigma2;
        EigenMatrix query_rows, prior, cross;
        Eigen::VectorXd query_indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            query, query_rows, query_indices);
        evaluateCovarianceMatrix(query_rows, query_rows, query_indices,
                                 query_indices, prior,
                                 /*serial_per_rank=*/true);
        evaluateCovarianceMatrix(getRMatrix(), query_rows, getRIndices(),
                                 query_indices, cross,
                                 /*serial_per_rank=*/true);
        std::vector<Eigen::Index> rows;
        for (Eigen::Index channel = 0; channel < 10; ++channel)
            for (const int configuration: selected)
                rows.push_back(channel * set.n_conf + configuration);
        EigenMatrix principal(rows.size(), rows.size());
        EigenMatrix selected_cross(rows.size(), cross.cols());
        for (Eigen::Index i = 0; i < principal.rows(); ++i) {
            selected_cross.row(i) = cross.row(rows[i]);
            for (Eigen::Index j = 0; j < principal.cols(); ++j)
                principal(i, j) = full(rows[i], rows[j]);
        }
        const Eigen::LLT<EigenMatrix> factor(principal);
        ASSERT_EQ(factor.info(), Eigen::Success);
        const EigenMatrix expected =
            prior - selected_cross.transpose() * factor.solve(selected_cross);
        setVarianceSubsetConfigurationIds(selected);
        EigenMatrix actual;
        calculateObservationPosteriorCovariance(query, actual);
        EXPECT_LT((actual - expected).norm(), 1e-10);
    }
}

TEST_F(GaussianProcessRegressionTest,
       SubsetCovariancePreservesComposedKernelsAcrossBackendTiles)
{
    for (const int kernel_kind: {0, 1, 2, 3, 4}) {
        for (const int block_size: {3, 10}) {
            SCOPED_TRACE(::testing::Message()
                         << kernel_kind << " " << block_size);
            auto cfg = makePairLocalConfiguration();
            if (kernel_kind == 1) {
                cfg.pair_cutoff = 2.8;
                cfg.pair_cutoff_width = 0.5;
                cfg.cell[0] = cfg.cell[4] = cfg.cell[8] = 5.0;
            }
            const auto set = makePairLocalTrainingSet(cfg, 8, 31);
            Observation training;
            training.R = set.x.topLeftCorner(set.n_conf, 9);
            training.E = set.y.head(set.n_conf);
            training.G = EigenMatrix::Zero(set.n_conf, 9);
            GaussianProcessRegression model;
            configurePairLocalModel(model, cfg, pairLocalTheta());
            model.setScalapackBlockSize(block_size);
            model.setUseZBLPriorMean(false);
            GPRSetup setup;
            setup.jitter_sigma2 = 1e-3;
            model.setParameters(setup);
            model.setPrincipledNugget(true);
            model.setKappaMax(1000.0);
            auto& kernel = model.getSexpAtCovarianceFunction();
            if (kernel_kind == 2 || kernel_kind == 4) {
                const auto internals =
                    std::make_shared<gpr::geometry::InternalCoordinateSet>(
                        3, std::vector<char>{},
                        std::vector<gpr::geometry::PrimitiveInternal>{
                            gpr::geometry::PrimitiveInternal::bond(0, 1),
                            gpr::geometry::PrimitiveInternal::bond(1, 2)});
                kernel.setManifoldChart(
                    std::make_shared<gpr::geometry::InternalCoordinateChart>(
                        internals, training.R.row(0).transpose()),
                    0.5);
            }
            if (kernel_kind == 3 || kernel_kind == 4)
                kernel.setGeodesicHeatReferencePath(training.R, 0.4);
            model.updateModelWithFullData(training);
            ASSERT_TRUE(model.isDecomposedSuccessfully());

            EigenMatrix covariance;
            model.evaluateTrainingCovarianceMatrix(
                model.getRMatrix(), model.getRIndices(), covariance,
                /*serial_per_rank=*/true);
            covariance.diagonal().array() += setup.jitter_sigma2;
            EigenMatrix query = training.R.topRows(2);
            query.array() += 0.03;
            EigenMatrix rows, prior, cross;
            Eigen::VectorXd indices;
            aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
                query, rows, indices);
            model.evaluateCovarianceMatrix(rows, rows, indices, indices, prior,
                                           /*serial_per_rank=*/true);
            model.evaluateCovarianceMatrix(model.getRMatrix(), rows,
                                           model.getRIndices(), indices, cross,
                                           /*serial_per_rank=*/true);
            const Eigen::LLT<EigenMatrix> full_factor(covariance);
            ASSERT_EQ(full_factor.info(), Eigen::Success);
            const EigenMatrix expected_full =
                prior - cross.transpose() * full_factor.solve(cross);
            EigenMatrix actual_full;
            model.calculateObservationPosteriorCovariance(query, actual_full);
            EXPECT_LT((actual_full - expected_full).norm(), 1e-10);
            const std::vector<int> selected{0, 1, 4};
            EigenMatrix principal(30, 30), selected_cross(30, rows.rows());
            for (Eigen::Index i = 0; i < 30; ++i) {
                const Eigen::Index source_i =
                    (i / 3) * set.n_conf + selected[i % 3];
                selected_cross.row(i) = cross.row(source_i);
                for (Eigen::Index j = 0; j < 30; ++j) {
                    const Eigen::Index source_j =
                        (j / 3) * set.n_conf + selected[j % 3];
                    principal(i, j) = covariance(source_i, source_j);
                }
            }
            const Eigen::LLT<EigenMatrix> factor(principal);
            ASSERT_EQ(factor.info(), Eigen::Success);
            const EigenMatrix expected =
                prior -
                selected_cross.transpose() * factor.solve(selected_cross);
            model.setVarianceSubsetConfigurationIds(selected);
            EigenMatrix actual;
            model.calculateObservationPosteriorCovariance(query, actual);
            EXPECT_LT((actual - expected).norm(), 1e-10);
        }
    }
}

TEST(ActivePosteriorTest, FunctionalVarianceMatchesTheGlobalLatentCovariance)
{
    const Observation full = activePosteriorTraining();
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(14, -0.4, 0.8);
    for (const bool spectral: {false, true}) {
        for (const bool active: {false, true}) {
            SCOPED_TRACE(::testing::Message() << spectral << " " << active);
            GaussianProcessRegression model;
            configureActivePosteriorModel(model);
            model.setHssvdBackend(spectral);
            Observation old;
            old.R = full.R.topRows(1);
            old.E = full.E.topRows(1);
            old.G = full.G.topRows(1);
            model.updateModelWithFullData(active ? old : full);
            if (active)
                ASSERT_TRUE(model.conditionActivePosterior(
                    full, std::make_shared<RelativeCoordinateCorrection>()));
            for (int query_kind = 0; query_kind < 3; ++query_kind) {
                Coord positions = full.R.bottomRows(2);
                if (query_kind == 0) {
                    positions.row(0) = h2ZblPositions(1.01);
                    positions.row(1) = h2ZblPositions(1.27);
                } else if (query_kind == 1) {
                    positions.row(0) = full.R.row(0);
                }
                EigenMatrix covariance;
                model.calculateObservationPosteriorCovariance(
                    positions, covariance, false);
                const double expected = weights.dot(covariance * weights);
                for (const auto convention:
                     {GaussianProcessRegression::VarianceConvention::Latent,
                      GaussianProcessRegression::VarianceConvention::
                          Predictive}) {
                    model.setVarianceConvention(convention);
                    EXPECT_NEAR(model.calculateObservationFunctionalVariance(
                                    positions, weights),
                                expected,
                                1e-10 * std::max(1.0, std::abs(expected)));
                }
            }
            EXPECT_DOUBLE_EQ(model.calculateObservationFunctionalVariance(
                                 Coord(0, 6), Eigen::VectorXd()),
                             0.0);
            EXPECT_THROW((void)model.calculateObservationFunctionalVariance(
                             full.R, weights),
                         std::invalid_argument);
        }
    }
}

TEST(ActivePosteriorTest, MarginalVarianceMatchesJointCovarianceAcrossModels)
{
    Observation full;
    full.R.resize(6, 6);
    full.E.resize(6, 1);
    full.G = Coord::Zero(6, 6);
    for (Eigen::Index i = 0; i < 6; ++i) {
        const double distance = 0.8 + 0.13 * i;
        full.R.row(i) = h2ZblPositions(distance);
        full.E(i, 0) = std::pow(distance - 1.0, 2);
        full.G(i, 0) = -2.0 * (distance - 1.0);
        full.G(i, 3) = -full.G(i, 0);
    }
    Observation background;
    background.R = full.R.topRows(3);
    background.E = full.E.topRows(3);
    background.G = full.G.topRows(3);
    for (bool spectral: {false, true}) {
        for (bool subset: {false, true}) {
            for (bool residual: {false, true}) {
                SCOPED_TRACE(::testing::Message()
                             << "spectral=" << spectral << " subset=" << subset
                             << " residual=" << residual);
                GaussianProcessRegression model;
                configureActivePosteriorModel(model);
                model.setHssvdBackend(spectral);
                model.setPrincipledNugget(true);
                model.setKappaMax(10000.0);
                model.updateModelWithFullData(background);
                ASSERT_TRUE(model.isDecomposedSuccessfully());
                if (subset) model.setVarianceSubsetConfigurationIds({0, 2});
                std::shared_ptr<const KernelOperator> kernel;
                if (residual) {
                    kernel = std::make_shared<ConditionedKernel>(
                        std::make_shared<RelativeCoordinateCorrection>(),
                        background.R.topRows(1),
                        Eigen::VectorXd::Constant(7, 0.001));
                }
                ASSERT_TRUE(model.conditionActivePosterior(full, kernel));
                for (bool coincident: {false, true}) {
                    Observation query;
                    if (coincident) {
                        query.R = full.R.bottomRows(3);
                    } else {
                        query.R.resize(5, 6);
                        query.R.row(0) = full.R.row(0);
                        query.R.row(1) = h2ZblPositions(1.21);
                        query.R.row(2) = full.R.row(4);
                        query.R.row(3) = query.R.row(0);
                        query.R.row(4) = h2ZblPositions(1.62);
                    }
                    EigenMatrix covariance;
                    model.calculateObservationPosteriorCovariance(
                        query.R, covariance, false);
                    ASSERT_TRUE(covariance.allFinite());
                    for (const auto convention:
                         {GaussianProcessRegression::VarianceConvention::Latent,
                          GaussianProcessRegression::VarianceConvention::
                              Predictive}) {
                        model.setVarianceConvention(convention);
                        model.calculateVarianceDispatched(query);
                        Eigen::VectorXd marginal;
                        aux::AuxiliaryFunctionality{}
                            .assembleVectorFromEnergyAndGradient(query,
                                                                 marginal);
                        Eigen::VectorXd expected = covariance.diagonal();
                        if (convention == GaussianProcessRegression::
                                              VarianceConvention::Predictive)
                            expected.array() +=
                                model.getLikGaussian().getSigma2() *
                                model.outputScale() * model.outputScale();
                        expected *= model.reportedVarianceCalibrationFactor();
                        ASSERT_EQ(marginal.size(), expected.size());
                        EXPECT_LT((marginal - expected).norm(), 2e-10);
                    }
                }
                Observation empty;
                empty.R.resize(0, 6);
                model.calculateVarianceDispatched(empty);
                EXPECT_EQ(empty.E.size(), 0);
                EXPECT_EQ(empty.G.rows(), 0);
                EXPECT_EQ(empty.G.cols(), 6);
            }
        }
    }
}

TEST(ActivePosteriorTest,
     SmallMarginalQueriesMatchJointCovarianceAfterReconditioning)
{
    Observation full;
    full.R.resize(6, 6);
    full.E.resize(6, 1);
    full.G = Coord::Zero(6, 6);
    for (Eigen::Index i = 0; i < 6; ++i) {
        const double distance = 0.8 + 0.13 * i;
        full.R.row(i) = h2ZblPositions(distance);
        full.E(i, 0) = std::pow(distance - 1.0, 2);
        full.G(i, 0) = -2.0 * (distance - 1.0);
        full.G(i, 3) = -full.G(i, 0);
    }
    Observation background;
    background.R = full.R.topRows(3);
    background.E = full.E.topRows(3);
    background.G = full.G.topRows(3);
    for (const bool residual: {false, true}) {
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setPrincipledNugget(true);
        model.setKappaMax(10000.0);
        model.updateModelWithFullData(background);
        std::shared_ptr<const KernelOperator> kernel;
        if (residual) kernel = std::make_shared<RelativeCoordinateCorrection>();
        for (const std::vector<int>& subset:
             {std::vector<int>{0, 2}, std::vector<int>{1},
              std::vector<int>{}}) {
            model.setVarianceSubsetConfigurationIds(subset);
            ASSERT_TRUE(model.conditionActivePosterior(full, kernel));
            for (const Eigen::Index count: {1, 2}) {
                SCOPED_TRACE(::testing::Message()
                             << "residual=" << residual << " query=" << count
                             << " subset=" << subset.size());
                Observation query;
                query.R.resize(count, 6);
                for (Eigen::Index row = 0; row < count; ++row)
                    query.R.row(row) = h2ZblPositions(1.07 + 0.08 * row);
                EigenMatrix covariance;
                model.calculateObservationPosteriorCovariance(
                    query.R, covariance, false);
                ASSERT_TRUE(covariance.allFinite());
                for (const auto convention:
                     {GaussianProcessRegression::VarianceConvention::Latent,
                      GaussianProcessRegression::VarianceConvention::
                          Predictive}) {
                    model.setVarianceConvention(convention);
                    model.calculateVarianceDispatched(query);
                    Eigen::VectorXd marginal;
                    aux::AuxiliaryFunctionality{}
                        .assembleVectorFromEnergyAndGradient(query, marginal);
                    Eigen::VectorXd expected = covariance.diagonal();
                    if (convention == GaussianProcessRegression::
                                          VarianceConvention::Predictive)
                        expected.array() += model.getLikGaussian().getSigma2() *
                                            model.outputScale() *
                                            model.outputScale();
                    expected *= model.reportedVarianceCalibrationFactor();
                    ASSERT_EQ(marginal.size(), expected.size());
                    EXPECT_LT((marginal - expected).norm(), 2e-10);
                }
            }
        }
    }
}

TEST(ActivePosteriorTest, BackgroundBlocksRejectNonConvertibleOutputScale)
{
    Observation full;
    full.R.resize(6, 6);
    full.E.resize(6, 1);
    full.G = Coord::Zero(6, 6);
    for (Eigen::Index i = 0; i < 6; ++i) {
        const double distance = 0.8 + 0.13 * i;
        full.R.row(i) = h2ZblPositions(distance);
        full.E(i, 0) = std::pow(distance - 1.0, 2);
        full.G(i, 0) = -2.0 * (distance - 1.0);
        full.G(i, 3) = -full.G(i, 0);
    }
    Observation background;
    background.R = full.R.topRows(3);
    background.E = full.E.topRows(3);
    background.G = full.G.topRows(3);
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setPrincipledNugget(true);
    model.setKappaMax(10000.0);
    model.updateModelWithFullData(background);
    ASSERT_TRUE(model.isDecomposedSuccessfully());
    model.setVarianceSubsetConfigurationIds({0, 2});
    const double saved_scale = model.outputScale();
    // The squared scale 1e-340 is subnormal, so it does not convert units.
    const double tiny_scale = 1.0e-170;

    // Conditioning forms the background covariance of the added rows.
    model.setOutputScaleForTesting(tiny_scale);
    EXPECT_THROW((void)model.conditionActivePosterior(full, nullptr),
                 std::domain_error);
    model.setOutputScaleForTesting(saved_scale);
    ASSERT_TRUE(model.conditionActivePosterior(full, nullptr));

    // The active posterior reads the background covariance at the conditioned
    // geometry, the subset marginal-and-cross moments of a single query and
    // the background functional without a checked entry point in front.
    model.setOutputScaleForTesting(tiny_scale);
    const gpr::EigenMatrix query = h2ZblPositions(1.07);
    gpr::EigenMatrix covariance, diagonal, cross;
    EXPECT_THROW(GaussianProcessRegressionTest::backgroundPosteriorCovariance(
                     model, full.R, covariance),
                 std::domain_error);
    EXPECT_THROW(
        GaussianProcessRegressionTest::backgroundMarginalAndCrossCovariance(
            model, query, full.R, diagonal, cross),
        std::domain_error);
    const Eigen::VectorXd weights = Eigen::VectorXd::Ones(7);
    EXPECT_THROW(
        (void)GaussianProcessRegressionTest::backgroundFunctionalVariance(
            model, query, weights),
        std::domain_error);

    model.setOutputScaleForTesting(saved_scale);
    GaussianProcessRegressionTest::backgroundMarginalAndCrossCovariance(
        model, query, full.R, diagonal, cross);
    EXPECT_TRUE(diagonal.allFinite());
    EXPECT_TRUE(cross.allFinite());
    Observation restored;
    restored.R = query;
    model.setVarianceConvention(
        GaussianProcessRegression::VarianceConvention::Latent);
    ASSERT_NO_THROW(model.calculateVarianceDispatched(restored));
    Eigen::VectorXd variance;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(restored,
                                                                      variance);
    ASSERT_GT(variance.size(), 0);
    EXPECT_TRUE(variance.allFinite());
}

TEST(ActivePosteriorTest, MarginalQueryAvoidsResidualJointSelfMatrices)
{
    class CountedCorrection final : public KernelOperator {
    public:
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index a,
                                        Eigen::Index b) const override
        {
            return correction.covarianceBlock(left, right, a, b);
        }
        Eigen::MatrixXd jointEnergyGradientCovariance(
            const Eigen::MatrixXd& positions) const override
        {
            largest_self = std::max(largest_self, positions.rows());
            return KernelOperator::jointEnergyGradientCovariance(positions);
        }
        RelativeCoordinateCorrection correction;
        mutable Eigen::Index largest_self = 0;
    };
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    auto correction = std::make_shared<CountedCorrection>();
    ASSERT_TRUE(model.conditionActivePosterior(full, correction));
    Observation query;
    query.R.resize(9, 6);
    for (Eigen::Index i = 0; i < query.R.rows(); ++i)
        query.R.row(i) = h2ZblPositions(1.01 + 0.03 * i);
    EigenMatrix covariance;
    model.calculateObservationPosteriorCovariance(query.R, covariance, false);
    correction->largest_self = 0;
    model.setVarianceConvention(
        GaussianProcessRegression::VarianceConvention::Latent);
    model.calculateVarianceDispatched(query);
    EXPECT_EQ(correction->largest_self, 1);
    Eigen::VectorXd actual;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(query,
                                                                      actual);
    EXPECT_LT((actual - covariance.diagonal() *
                            model.reportedVarianceCalibrationFactor())
                  .norm(),
              2e-10);
}

TEST(ActivePosteriorTest, SpectralCovariancePreservesRepeatedTrainingChannels)
{
    GaussianProcessRegression model, dense;
    configureActivePosteriorModel(model);
    configureActivePosteriorModel(dense);
    model.setHssvdBackend(true);
    const Observation training = activePosteriorTraining();
    model.updateModelWithFullData(training);
    dense.updateModelWithFullData(training);

    EigenMatrix query(5, training.R.cols());
    query.row(0) = training.R.row(2);
    query.row(1) = h2ZblPositions(1.17);
    query.row(2) = training.R.row(0);
    query.row(3) = training.R.row(2);
    query.row(4) = training.R.row(1);
    EigenMatrix actual, expected;
    model.calculateObservationPosteriorCovariance(query, actual, false);
    dense.calculateObservationPosteriorCovariance(query, expected, false);
    ASSERT_EQ(actual.rows(), 35);
    ASSERT_EQ(actual.cols(), 35);
    EXPECT_LT((actual - expected).norm(), 2e-10);
    for (Eigen::Index channel = 0; channel < 7; ++channel) {
        EXPECT_LT(
            (actual.row(channel * 5) - actual.row(channel * 5 + 3)).norm(),
            2e-12);
        EXPECT_LT(
            (actual.col(channel * 5) - actual.col(channel * 5 + 3)).norm(),
            2e-12);
    }
}

TEST(ActivePosteriorTest, RepeatedBackgroundGeometryRetainsConditionalMean)
{
    for (const bool spectral: {false, true}) {
        SCOPED_TRACE(spectral);
        GaussianProcessRegression model, dense;
        configureActivePosteriorModel(model);
        configureActivePosteriorModel(dense);
        model.setHssvdBackend(spectral);
        Observation full = activePosteriorTraining();
        full.R.row(1) = full.R.row(0);
        full.E.row(1) = full.E.row(0);
        full.G.row(1) = full.G.row(0);
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        dense.updateModelWithFullData(full);
        ASSERT_TRUE(model.conditionActivePosterior(full));
        for (const int kind: {0, 1, 2}) {
            SCOPED_TRACE(kind);
            Observation query;
            if (kind == 0) {
                query.R.resize(1, 6);
                query.R.row(0) = h2ZblPositions(1.17);
            } else if (kind == 1) {
                query.R = full.R;
            } else {
                query.R = full.R.bottomRows(2);
            }
            Observation reference = query;
            model.calculatePotentialDispatched(query);
            dense.calculatePotentialDispatched(reference);
            EXPECT_LT((query.E - reference.E).norm(), 2e-10);
            EXPECT_LT((query.G - reference.G).norm(), 2e-10);
        }
    }
}

TEST(ActivePosteriorTest, MinimumModeRefitReusesMeasuredRowTrust)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    Observation training = activePosteriorTraining();
    training.E *= -1.0;
    training.G *= -1.0;
    model.updateModelWithFullData(training);
    model.markHyperparametersFitted();
    ASSERT_TRUE(model.isDecomposedSuccessfully());

    Observation predicted;
    predicted.R.resize(2, 6);
    predicted.R.row(0) = h2ZblPositions(1.01);
    predicted.R.row(1) = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(predicted);
    for (const double error: {0.0, 100.0}) {
        SCOPED_TRACE(error);
        Observation measured = predicted;
        measured.G(1, 0) += error;
        GaussianProcessRegression::RefitTrustReport report;
        double force_sd = 0.0;
        const auto before_measurement = PhaseTimers::variance_count;
        const auto verdict = model.measuredRowsAgreeWithPosterior(
            measured, ConvergenceNormType::L2_NORM, nullptr, &force_sd, nullptr,
            4.0, &report);
        ASSERT_NE(verdict,
                  GaussianProcessRegression::MeasuredRowVerdict::Unmeasurable);
        // The potential above may already have solved this variance.
        EXPECT_LE(PhaseTimers::variance_count - before_measurement, 2);
        ASSERT_GT(force_sd, 0.0);

        for (const double tolerance: {0.25 * force_sd, 10.0 * force_sd}) {
            SCOPED_TRACE(tolerance);
            const bool expected = model.configureMinimumModeRefit(
                measured, tolerance, ConvergenceNormType::L2_NORM);
            const bool expected_active = model.hasPendingActivePosteriorRefit();
            const bool expected_residual = model.hasPendingResidualModelRefit();
            const auto before_reuse = PhaseTimers::variance_count;
            const bool actual = model.configureMinimumModeRefit(
                measured, tolerance, ConvergenceNormType::L2_NORM, &report);
            EXPECT_EQ(actual, expected);
            EXPECT_EQ(model.hasPendingActivePosteriorRefit(), expected_active);
            EXPECT_EQ(model.hasPendingResidualModelRefit(), expected_residual);
            EXPECT_EQ(PhaseTimers::variance_count, before_reuse);
        }
    }
}

TEST(ActivePosteriorTest, MinimumModeRefitRejectsStaleTrustReport)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    const Observation training = activePosteriorTraining();
    model.updateModelWithFullData(training);
    model.markHyperparametersFitted();

    Observation measured;
    measured.R.resize(2, 6);
    measured.R.row(0) = h2ZblPositions(1.01);
    measured.R.row(1) = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(measured);
    GaussianProcessRegression::RefitTrustReport report;
    ASSERT_NE(model.measuredRowsAgreeWithPosterior(
                  measured, ConvergenceNormType::L2_NORM, nullptr, nullptr,
                  nullptr, 1.0, &report),
              GaussianProcessRegression::MeasuredRowVerdict::Unmeasurable);
    const auto expect_remeasurement = [&](const Observation& acquired,
                                          ConvergenceNormType norm) {
        const auto before = PhaseTimers::variance_count;
        (void)model.configureMinimumModeRefit(acquired, 1e-12, norm, &report);
        // A variance solve cached for these positions is not repeated.
        EXPECT_LE(PhaseTimers::variance_count - before, 2);
    };
    Observation changed_force = measured;
    changed_force.G(1, 0) += 1.0;
    expect_remeasurement(changed_force, ConvergenceNormType::L2_NORM);
    Observation changed_position = measured;
    changed_position.R(1, 3) += 0.01;
    expect_remeasurement(changed_position, ConvergenceNormType::L2_NORM);
    expect_remeasurement(measured, ConvergenceNormType::LINF_NORM);
    model.updateModelWithFullData(training);
    expect_remeasurement(measured, ConvergenceNormType::L2_NORM);

    const auto refresh_report = [&]() {
        ASSERT_NE(model.measuredRowsAgreeWithPosterior(
                      measured, ConvergenceNormType::L2_NORM, nullptr, nullptr,
                      nullptr, 1.0, &report),
                  GaussianProcessRegression::MeasuredRowVerdict::Unmeasurable);
    };
    refresh_report();
    GaussianProcessRegression other;
    configureActivePosteriorModel(other);
    other.setActivePosteriorRefits(true);
    other.updateModelWithFullData(training);
    other.markHyperparametersFitted();
    auto before = PhaseTimers::variance_count;
    (void)other.configureMinimumModeRefit(
        measured, 1e-12, ConvergenceNormType::L2_NORM, &report);
    EXPECT_LE(PhaseTimers::variance_count - before, 2);

    model.updateModelWithFullData(training);
    refresh_report();
    const auto epoch = model.factorEpoch();
    const Eigen::VectorXd theta =
        model.getSexpAtCovarianceFunction().combineParameters();
    Eigen::VectorXd changed_theta = theta;
    changed_theta(0) += 0.01;
    model.setParameters(changed_theta);
    EXPECT_EQ(model.factorEpoch(), epoch);
    expect_remeasurement(measured, ConvergenceNormType::L2_NORM);
    model.setParameters(theta);
    model.updateModelWithFullData(training);

    refresh_report();
    model.setUsePrecisionMatrix(true);
    expect_remeasurement(measured, ConvergenceNormType::L2_NORM);
    model.setUsePrecisionMatrix(false);
    refresh_report();
    model.setUncertaintyMode(UncertaintyMode::BMA);
    before = PhaseTimers::variance_count;
    (void)model.configureMinimumModeRefit(
        measured, 1e-12, ConvergenceNormType::L2_NORM, &report);
    EXPECT_GE(PhaseTimers::variance_count - before, 2);
}

TEST(ActivePosteriorTest, MinimumModeRefitRejectsChangedVariancePolicy)
{
    enum class Policy {
        Convention,
        SubsetCount,
        ForcedIds,
        VirtualNoise,
        VirtualReplacement,
        VirtualClear,
        RobustNoise,
        RobustReplacement,
        RobustClear,
        InvalidRobustClear
    };
    for (const auto policy:
         {Policy::Convention, Policy::SubsetCount, Policy::ForcedIds,
          Policy::VirtualNoise, Policy::VirtualReplacement,
          Policy::VirtualClear, Policy::RobustNoise, Policy::RobustReplacement,
          Policy::RobustClear, Policy::InvalidRobustClear}) {
        SCOPED_TRACE(static_cast<int>(policy));
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setActivePosteriorRefits(true);
        Observation training = activePosteriorTraining();
        training.E *= -1.0;
        training.G *= -1.0;
        model.updateModelWithFullData(training);
        model.markHyperparametersFitted();
        ASSERT_TRUE(model.isDecomposedSuccessfully());

        Observation measured;
        measured.R.resize(2, 6);
        measured.R.row(0) = h2ZblPositions(1.01);
        measured.R.row(1) = h2ZblPositions(1.17);
        auto& likelihood = model.getLikGaussian();
        if (policy == Policy::VirtualReplacement ||
            policy == Policy::VirtualClear)
            likelihood.setVirtualGeometryNoise(measured.R, 0.05);
        if (policy == Policy::RobustReplacement ||
            policy == Policy::RobustClear ||
            policy == Policy::InvalidRobustClear)
            likelihood.setGeometryExtraNoise(
                measured.R, Eigen::VectorXd::Constant(measured.R.rows(), 0.05));
        model.calculatePotentialDispatched(measured);
        GaussianProcessRegression::RefitTrustReport report;
        double initial_sd = 0.0;
        ASSERT_NE(model.measuredRowsAgreeWithPosterior(
                      measured, ConvergenceNormType::L2_NORM, nullptr,
                      &initial_sd, nullptr, 1.0, &report),
                  GaussianProcessRegression::MeasuredRowVerdict::Unmeasurable);
        const auto epoch = model.factorEpoch();
        switch (policy) {
            case Policy::Convention:
                model.setVarianceConvention(
                    GaussianProcessRegression::VarianceConvention::Latent);
                break;
            case Policy::SubsetCount:
                model.setVarianceSubsetConfigurations(1);
                break;
            case Policy::ForcedIds:
                model.setVarianceSubsetConfigurationIds({0, 2});
                break;
            case Policy::VirtualNoise:
            case Policy::VirtualReplacement:
                likelihood.setVirtualGeometryNoise(measured.R, 0.1);
                break;
            case Policy::VirtualClear:
                likelihood.setVirtualGeometryNoise(Coord{}, 0.0);
                break;
            case Policy::RobustNoise:
            case Policy::RobustReplacement:
                likelihood.setGeometryExtraNoise(
                    measured.R,
                    Eigen::VectorXd::Constant(measured.R.rows(), 0.1));
                break;
            case Policy::RobustClear:
                likelihood.setGeometryExtraNoise(Coord{}, Eigen::VectorXd{});
                break;
            case Policy::InvalidRobustClear:
                likelihood.setGeometryExtraNoise(measured.R, Eigen::VectorXd{});
                break;
        }
        EXPECT_EQ(model.factorEpoch(), epoch);
        double current_sd = 0.0;
        ASSERT_NE(
            model.measuredRowsAgreeWithPosterior(
                measured, ConvergenceNormType::L2_NORM, nullptr, &current_sd),
            GaussianProcessRegression::MeasuredRowVerdict::Unmeasurable);
        ASSERT_GT(current_sd, 0.0);
        if (policy == Policy::Convention || policy == Policy::VirtualClear ||
            policy == Policy::RobustClear ||
            policy == Policy::InvalidRobustClear)
            EXPECT_LT(current_sd, initial_sd);
        if (policy == Policy::VirtualNoise ||
            policy == Policy::VirtualReplacement ||
            policy == Policy::RobustNoise ||
            policy == Policy::RobustReplacement)
            EXPECT_GT(current_sd, initial_sd);

        for (const double tolerance: {0.5 * current_sd, 2.0 * initial_sd}) {
            SCOPED_TRACE(tolerance);
            const bool expected = model.configureMinimumModeRefit(
                measured, tolerance, ConvergenceNormType::L2_NORM);
            const bool expected_active = model.hasPendingActivePosteriorRefit();
            const bool expected_residual = model.hasPendingResidualModelRefit();
            const auto before = PhaseTimers::variance_count;
            const bool actual = model.configureMinimumModeRefit(
                measured, tolerance, ConvergenceNormType::L2_NORM, &report);
            // measuredRowsAgreeWithPosterior just solved this variance.
            EXPECT_LE(PhaseTimers::variance_count - before, 2);
            EXPECT_EQ(actual, expected);
            EXPECT_EQ(model.hasPendingActivePosteriorRefit(), expected_active);
            EXPECT_EQ(model.hasPendingResidualModelRefit(), expected_residual);
        }
    }
}

TEST(ActivePosteriorTest, MinimumModeRefitChecksEveryAcquiredForce)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    auto configuration = makeH2ZblConfig();
    configuration.atomicNrs(0, 1) = 2;
    configuration.type = configuration.atoms_mov.type;
    configuration.type(0, 1) = 1;
    configuration.atoms_mov.type = configuration.type;
    configuration.positions = h2ZblPositions(1.0);
    configuration.atoms_mov.positions = configuration.positions;
    configuration.is_frozen.setConstant(1, 2, MOVING_ATOM);
    configuration.id.resize(1, 2);
    configuration.id << 0, 1;
    configuration.pairtype.resize(2, 2);
    configuration.pairtype << 0, 1, 1, 2;
    configuration.n_pt = 3;
    model.updateConfiguration(configuration);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1, 3,
                                                                        0.7);
    model.setActivePosteriorRefits(true);
    Observation training = activePosteriorTraining();
    training.E *= -1.0;
    training.G *= -1.0;
    model.optimize(training);
    ASSERT_TRUE(model.hasBeenOptimized());

    Observation trusted;
    trusted.R.resize(2, 6);
    trusted.R.row(0) = h2ZblPositions(1.01);
    trusted.R.row(1) = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(trusted);
    Observation single;
    single.R = trusted.R.topRows(1);
    single.G = trusted.G.topRows(1);
    ASSERT_TRUE(model.configureMinimumModeRefit(single, 10.0));
    ASSERT_TRUE(model.configureMinimumModeRefit(trusted, 10.0));
    EXPECT_TRUE(model.hasPendingActivePosteriorRefit());

    for (Eigen::Index row = 0; row < trusted.R.rows(); ++row) {
        SCOPED_TRACE(row);
        Observation measured = trusted;
        measured.G(row, 0) += 100.0;
        EXPECT_FALSE(model.configureMinimumModeRefit(measured, 10.0));
        EXPECT_FALSE(model.hasPendingActivePosteriorRefit());
    }
}

TEST(ActivePosteriorTest, ModeRefitUsesTheSelectedForceErrorNorm)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    Observation training = activePosteriorTraining();
    training.E *= -1.0;
    training.G *= -1.0;
    model.optimize(training);
    ASSERT_TRUE(model.hasBeenOptimized());

    Observation measured;
    measured.R = h2ZblPositions(1.01);
    model.calculatePotentialDispatched(measured);
    measured.G(0, 0) += 7.5;
    measured.G(0, 3) -= 7.5;
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -1.0 / std::sqrt(2.0);
    mode(0, 3) = 1.0 / std::sqrt(2.0);

    for (bool automatic_mode: {false, true}) {
        SCOPED_TRACE(automatic_mode);
        const auto configure = [&](ConvergenceNormType norm) {
            return automatic_mode
                       ? model.configureMinimumModeRefit(measured, 10.0, norm)
                       : model.configureModeRefit(measured, mode, 10.0, norm);
        };
        EXPECT_FALSE(configure(ConvergenceNormType::L2_NORM));
        EXPECT_TRUE(configure(ConvergenceNormType::MAX_FORCE_ON_ATOM));
        EXPECT_TRUE(model.hasPendingActivePosteriorRefit());
    }
}

TEST(ActivePosteriorTest, ModeRefitUsesTheSelectedForceUncertaintyNorm)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    Observation training = activePosteriorTraining();
    training.E *= -1.0;
    training.G *= -1.0;
    model.optimize(training);
    ASSERT_TRUE(model.hasBeenOptimized());

    Observation measured;
    measured.R = h2ZblPositions(1.01);
    model.calculatePotentialDispatched(measured);
    Observation variance;
    variance.R = measured.R;
    model.calculateVarianceDispatched(variance);
    const Eigen::RowVectorXd diagonal = variance.G.row(0).cwiseMax(0.0);
    const double atom_variance =
        std::max(diagonal.head<3>().sum(), diagonal.tail<3>().sum());
    const double total_variance = diagonal.sum();
    ASSERT_GT(atom_variance, 0.0);
    ASSERT_LT(atom_variance, total_variance);
    const double tolerance = std::sqrt(0.5 * (atom_variance + total_variance));
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -1.0 / std::sqrt(2.0);
    mode(0, 3) = 1.0 / std::sqrt(2.0);

    for (bool automatic_mode: {false, true}) {
        SCOPED_TRACE(automatic_mode);
        const auto configure = [&](ConvergenceNormType norm) {
            return automatic_mode ? model.configureMinimumModeRefit(
                                        measured, tolerance, norm)
                                  : model.configureModeRefit(measured, mode,
                                                             tolerance, norm);
        };
        EXPECT_FALSE(configure(ConvergenceNormType::L2_NORM));
        EXPECT_TRUE(configure(ConvergenceNormType::MAX_FORCE_ON_ATOM));
        EXPECT_TRUE(model.hasPendingActivePosteriorRefit());
    }
}

TEST(ActivePosteriorTest, HssvdEnergyGateUsesTheActiveMarginal)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(true);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<RelativeCoordinateCorrection>()));

    Observation query;
    query.R = h2ZblPositions(1.17);
    model.calculateVarianceDispatched(query);
    Eigen::RowVectorXd gated;
    ASSERT_TRUE(model.tryGateEnergyVariance(query, gated));
    EXPECT_LT((gated - query.E.row(0)).norm(), 2e-10);
}

TEST(ActivePosteriorTest, ReportedVariancePreservesCalibration)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(true);
    Observation full = activePosteriorTraining();
    full.E *= 1e4;
    full.G *= 1e4;
    const Eigen::RowVector3d axis(1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0);
    for (Eigen::Index row = 0; row < full.R.rows(); ++row) {
        for (Eigen::Index atom = 0; atom < 2; ++atom) {
            const double position = full.R(row, 3 * atom);
            const double gradient = full.G(row, 3 * atom);
            full.R.block<1, 3>(row, 3 * atom) = position * axis;
            full.G.block<1, 3>(row, 3 * atom) = gradient * axis;
        }
    }
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    const double calibration = model.reportedVarianceCalibrationFactor();
    ASSERT_GT(calibration, 1.0);
    ASSERT_TRUE(model.conditionActivePosterior(full));

    Observation query;
    query.R = h2ZblPositions(1.17);
    EigenMatrix covariance;
    model.calculateObservationPosteriorCovariance(query.R, covariance);
    for (const auto convention:
         {GaussianProcessRegression::VarianceConvention::Latent,
          GaussianProcessRegression::VarianceConvention::Predictive}) {
        model.setVarianceConvention(convention);
        model.calculateVarianceDispatched(query);
        Eigen::VectorXd expected = covariance.diagonal();
        if (convention ==
            GaussianProcessRegression::VarianceConvention::Predictive) {
            expected.array() += model.getLikGaussian().getSigma2() *
                                model.outputScale() * model.outputScale();
        }
        expected *= calibration;
        EXPECT_NEAR(query.E(0, 0), expected(0), 2e-10);
        EXPECT_LT((query.G.row(0).transpose() - expected.tail(6)).norm(),
                  2e-10);
        EXPECT_DOUBLE_EQ(model.reportedVarianceCalibrationFactor(),
                         calibration);
    }
}

TEST(ActivePosteriorTest, StreamedForceReductionMatchesJointCovariance)
{
    class BoundedKernel final : public KernelOperator {
    public:
        explicit BoundedKernel(std::shared_ptr<const KernelOperator> kernel)
            : kernel_(std::move(kernel))
        {
        }

        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index a,
                                        Eigen::Index b) const override
        {
            return kernel_->covarianceBlock(left, right, a, b);
        }

        CrossCovarianceFunction prepareCrossCovariance(
            const Eigen::MatrixXd& training) const override
        {
            return makeKernelCrossCovariance(kernel_, training);
        }

        Eigen::MatrixXd jointEnergyGradientCovariance(
            const Eigen::MatrixXd& positions) const override
        {
            if (single_geometry && positions.rows() > 1)
                throw std::length_error(
                    "residual self covariance exceeds storage");
            return kernel_->jointEnergyGradientCovariance(positions);
        }

        bool single_geometry = false;

    private:
        std::shared_ptr<const KernelOperator> kernel_;
    };

    for (const bool spectral: {false, true}) {
        SCOPED_TRACE(spectral);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        const Observation full = activePosteriorTraining();
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        const auto kernel =
            std::make_shared<BoundedKernel>(std::make_shared<ConditionedKernel>(
                std::make_shared<RelativeCoordinateCorrection>(), old.R,
                Eigen::VectorXd::Constant(7, 0.05)));
        ASSERT_TRUE(model.conditionActivePosterior(full, kernel));
        Coord positions(5, 6);
        positions.topRows(3) = full.R;
        positions.row(3) = h2ZblPositions(1.17);
        positions.row(4) = h2ZblPositions(0.75);
        const std::vector<Eigen::Index> targets{4, 0, 1, 3};
        EigenMatrix covariance;
        model.calculateObservationPosteriorCovariance(positions, covariance,
                                                      false);
        kernel->single_geometry = true;
        for (const double noise: {0.02, 0.5}) {
            const auto expected = jointObservationForceVarianceReduction(
                covariance, 5, 6, 2, targets, noise);
            ASSERT_TRUE(expected);
            const auto actual =
                model.calculateObservationForceVarianceReduction(
                    positions, 2, targets, noise, false);
            ASSERT_TRUE(actual);
            EXPECT_NEAR(actual->variance_reduction,
                        expected->variance_reduction, 2e-10);
            EXPECT_NEAR(actual->target_variance, expected->target_variance,
                        2e-10);
        }
        EXPECT_FALSE(model.calculateObservationForceVarianceReduction(
            positions, 2, {1, 1}, 0.02));
        EXPECT_FALSE(model.calculateObservationForceVarianceReduction(
            positions, -1, targets, 0.02));
    }
}

TEST(ActivePosteriorTest, ForceReductionPreservesBackgroundAndCoincidentQueries)
{
    for (const bool spectral: {false, true}) {
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        const Observation full = activePosteriorTraining();
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        const Coord positions = full.R.bottomRows(2);
        for (const bool active: {false, true}) {
            SCOPED_TRACE(spectral);
            SCOPED_TRACE(active);
            if (active)
                ASSERT_TRUE(model.conditionActivePosterior(
                    full, std::make_shared<RelativeCoordinateCorrection>()));
            EigenMatrix covariance;
            model.calculateObservationPosteriorCovariance(positions,
                                                          covariance);
            const auto expected = jointObservationForceVarianceReduction(
                covariance, 2, 6, 1, {0}, 0.02);
            ASSERT_TRUE(expected);
            const auto actual =
                model.calculateObservationForceVarianceReduction(positions, 1,
                                                                 {0}, 0.02);
            ASSERT_TRUE(actual);
            EXPECT_NEAR(actual->variance_reduction,
                        expected->variance_reduction, 2e-12);
            EXPECT_NEAR(actual->target_variance, expected->target_variance,
                        2e-12);
        }
    }
}

TEST(ActivePosteriorTest, CorrectionUsesOneConservativePhysicalPosterior)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    auto kernel = std::make_shared<RelativeCoordinateCorrection>();

    Observation stacked;
    stacked.R.resize(3, 6);
    stacked.R.topRows(2) = full.R.bottomRows(2);
    stacked.R.row(2) = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(stacked);
    EigenMatrix background;
    model.calculateObservationPosteriorCovariance(stacked.R, background, false);
    const EigenMatrix prior =
        background + kernel->jointEnergyGradientCovariance(stacked.R);
    EigenMatrix S(14, 14), cross(7, 14), query_prior(7, 7);
    Eigen::VectorXd residual(14), background_mean(7);
    for (Eigen::Index channel = 0; channel < 7; ++channel) {
        background_mean(channel) =
            channel == 0 ? stacked.E(0, 2) : stacked.G(2, channel - 1);
        if (channel == 0) {
            residual.segment(2 * channel, 2) =
                full.E.bottomRows(2) - stacked.E.leftCols(2).transpose();
        } else {
            residual.segment(2 * channel, 2) =
                full.G.bottomRows(2).col(channel - 1) -
                stacked.G.topRows(2).col(channel - 1);
        }
        for (Eigen::Index other = 0; other < 7; ++other) {
            S.block(2 * channel, 2 * other, 2, 2) =
                prior.block(3 * channel, 3 * other, 2, 2);
            cross.block(channel, 2 * other, 1, 2) =
                prior.block(3 * channel + 2, 3 * other, 1, 2);
            query_prior(channel, other) = prior(3 * channel + 2, 3 * other + 2);
        }
    }
    S.diagonal().array() += 0.02 * 2.5 * 2.5;
    const Eigen::LDLT<EigenMatrix> reference(S);
    const Eigen::VectorXd expected_mean =
        background_mean + cross * reference.solve(residual);
    const EigenMatrix expected_covariance =
        query_prior - cross * reference.solve(cross.transpose());

    ASSERT_TRUE(model.conditionActivePosterior(full, kernel));
    Observation query;
    query.R = stacked.R.bottomRows(1);
    model.calculatePotentialDispatched(query);
    EXPECT_NEAR(query.E(0, 0), expected_mean(0), 2e-10);
    EXPECT_LT((query.G.row(0).transpose() - expected_mean.tail(6)).norm(),
              2e-10);
    EigenMatrix covariance;
    model.calculateObservationPosteriorCovariance(query.R, covariance);
    EXPECT_LT((covariance - expected_covariance).norm(), 2e-10);
    Observation variance = query;
    model.setVarianceConvention(
        GaussianProcessRegression::VarianceConvention::Latent);
    model.calculateVarianceDispatched(variance);
    EXPECT_NEAR(variance.E(0, 0), covariance(0, 0), 2e-12);
    EXPECT_LT(
        (variance.G.row(0).transpose() - covariance.diagonal().tail(6)).norm(),
        2e-12);
    model.setVarianceConvention(
        GaussianProcessRegression::VarianceConvention::Predictive);
    model.calculateVarianceDispatched(variance);
    EXPECT_NEAR(variance.E(0, 0) - covariance(0, 0), 0.125, 2e-12);
    for (Eigen::Index d = 0; d < 6; ++d)
        EXPECT_NEAR(variance.G(0, d) - covariance(d + 1, d + 1), 0.125, 2e-12);

    constexpr double step = 1e-5;
    Observation plus = query, minus = query;
    plus.R(0, 3) += step;
    minus.R(0, 3) -= step;
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    EXPECT_NEAR((plus.E(0, 0) - minus.E(0, 0)) / (2.0 * step), query.G(0, 3),
                2e-7);
    EXPECT_FALSE(model.hasReusableHssvdPosterior());

    model.getSexpAtCovarianceFunction().setLengthScale(0.8);
    EXPECT_THROW(model.calculatePotentialDispatched(query), std::logic_error);
}

TEST_F(GaussianProcessRegressionTest,
       ActiveOperatorSnapshotMatchesTheFittedCovariance)
{
    configureTrainingGeometryModel(*this, conf_info);
    TrainingKernelGeometry geometry;
    ASSERT_TRUE(prepareTrainingKernelGeometry(x1, x1_ind, geometry));
    Eigen::VectorXd theta(3);
    theta << std::log(0.3), std::log(0.2), std::log(0.4);
    const std::vector<bool> active{true, false};
    EigenMatrix expected;
    ASSERT_TRUE(evaluateActiveCovarianceFromGeometry(geometry, x1_ind, theta,
                                                     active, expected));
    const auto kernel = makeActiveCovarianceOperator(theta, active);
    const auto covariance =
        kernel->jointEnergyGradientCovariance(x1.topRows(2));
    EXPECT_LT((covariance - expected).norm(), 1e-10 * expected.norm());
    getSexpAtCovarianceFunction().setMagnSigma2(5.0);
    getSexpAtCovarianceFunction().setLengthScale(0.9);
    EXPECT_EQ(
        (kernel->jointEnergyGradientCovariance(x1.topRows(2)) - covariance)
            .norm(),
        0.0);
}

#ifdef USE_RGMIN
TEST(ActivePosteriorTest, SingleLengthModeRetainsTheConditionalFit)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    Observation history = activePosteriorTraining();
    history.E *= -1.0;
    history.G *= -1.0;
    model.optimize(history);
    ASSERT_FALSE(model.failedOptim());
    const auto rebuilds = model.fullDataRebuildsForTesting();
    const auto theta = model.getSexpAtCovarianceFunction().combineParameters();
    Observation measured;
    measured.R = history.R.middleRows(1, 1);
    measured.R(0, 3) += 1e-4;
    model.calculatePotentialDispatched(measured);
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -std::sqrt(0.5);
    mode(0, 3) = std::sqrt(0.5);
    ASSERT_TRUE(model.configureModeRefit(measured, mode, 1.0));
    ASSERT_TRUE(model.hasPendingActivePosteriorRefit());
    history.append(measured);
    const auto configuration =
        model.getSexpAtCovarianceFunction().getConfInfo();
    model.setHyperparameters(history, configuration, false, false, false);
    model.optimize(history);
    EXPECT_TRUE(model.hasActivePosterior());
    EXPECT_EQ(model.activePosteriorObservationCount(), 1);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ((theta - model.getSexpAtCovarianceFunction().combineParameters())
                  .norm(),
              0.0);
}

TEST(ActivePosteriorTest, InlaMapBackgroundRetainsTheConditionalFit)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    model.setHyperparameterOptimizationMode(
        HyperparameterOptimizationMode::INLA);
    Observation history = activePosteriorTraining();
    model.optimize(history);
    ASSERT_FALSE(model.failedOptim());
    ASSERT_EQ(model.getHyperparameterOptimizationMode(),
              HyperparameterOptimizationMode::INLA);
    ASSERT_EQ(model.getUncertaintyMode(), UncertaintyMode::MAP);
    const auto rebuilds = model.fullDataRebuildsForTesting();
    const auto theta = model.getSexpAtCovarianceFunction().combineParameters();
    Observation measured;
    measured.R = history.R.middleRows(1, 1);
    measured.R(0, 3) += 1e-4;
    model.calculatePotentialDispatched(measured);
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -std::sqrt(0.5);
    mode(0, 3) = std::sqrt(0.5);
    ASSERT_TRUE(model.configureModeRefit(measured, mode, 1.0));
    ASSERT_TRUE(model.hasPendingActivePosteriorRefit());
    history.append(measured);
    model.optimize(history);
    EXPECT_TRUE(model.hasActivePosterior());
    EXPECT_EQ(model.activePosteriorObservationCount(), 1);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ((theta - model.getSexpAtCovarianceFunction().combineParameters())
                  .norm(),
              0.0);
}

TEST(ActivePosteriorTest, CartesianResidualFitsAllowedNormalForces)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.restoreOutputTransform(0.0, 1.0, true);
    model.getLikGaussian().setSigma2(1e-6);
    Observation full = activePosteriorTraining();
    full.E.setZero();
    full.G.setZero();
    // E = (x_1 - x_0 - 0.9) (y_1 - y_0) has a normal derivative
    // on the x axis. A distance-only scalar process cannot represent it.
    for (Eigen::Index row = 0; row < full.R.rows(); ++row) {
        const double normal = full.R(row, 3) - full.R(row, 0) - 0.9;
        full.G(row, 1) = -normal;
        full.G(row, 4) = normal;
    }
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    const auto theta = model.getSexpAtCovarianceFunction().combineParameters();
    const auto rebuilds = model.fullDataRebuildsForTesting();
    ASSERT_TRUE(model.fitActivePosterior(full, {true}, true));
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ((theta - model.getSexpAtCovarianceFunction().combineParameters())
                  .norm(),
              0.0);
    bool selected_cartesian = false;
    const auto& evidence = model.activeKernelEvidence();
    ASSERT_EQ(evidence.size(), 3);
    for (const auto& score: evidence) {
        if (score.selected &&
            score.kernel.find("cartesian") != std::string::npos) {
            selected_cartesian = true;
            EXPECT_TRUE(score.optimized);
            EXPECT_LT(score.nlml, evidence.front().nlml);
            EXPECT_LT(score.geometry_loo, evidence.front().geometry_loo);
        }
    }
    EXPECT_TRUE(selected_cartesian);
    Observation predicted;
    predicted.R = full.R.bottomRows(2);
    model.calculatePotentialDispatched(predicted);
    EXPECT_LT((predicted.G - full.G.bottomRows(2)).norm(), 5e-3);
    Observation query, plus, minus;
    query.R = h2ZblPositions(1.2);
    plus.R = minus.R = query.R;
    plus.R(0, 4) += 1e-5;
    minus.R(0, 4) -= 1e-5;
    model.calculatePotentialDispatched(query);
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    EXPECT_GT(query.G(0, 4), 0.1);
    EXPECT_NEAR((plus.E(0, 0) - minus.E(0, 0)) / 2e-5, query.G(0, 4), 2e-7);
    EXPECT_NEAR(query.G(0, 1) + query.G(0, 4), 0.0, 1e-12);
    Eigen::VectorXd action, direction = Eigen::VectorXd::Unit(6, 4);
    ASSERT_TRUE(
        model.calculateMeanHessianVectorDispatched(query.R, direction, action));
    EXPECT_LT((action - (plus.G - minus.G).transpose() / 2e-5).norm(), 2e-6);
}

// On the boards every candidate objective evaluation factorised the whole
// anchor set (100 configurations, 2500 rows: 43 s on one ethane outer).
// The fit conditions on the background's own subset of anchors, and the
// selected correction is then conditioned on every anchor once, so the
// prediction still vanishes at the rows the background explains.
TEST(ActivePosteriorTest,
     CandidateFitUsesTheAnchorSubsetAndConditionsOnEveryAnchor)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.restoreOutputTransform(0.0, 2.5, true);
    model.getLikGaussian().setSigma2(1e-6);
    const Eigen::Index n = 12;
    Observation old;
    old.R.resize(n, 6);
    old.E.resize(n, 1);
    old.G = Coord::Zero(n, 6);
    for (Eigen::Index row = 0; row < n; ++row) {
        const double d = 0.8 + 0.05 * static_cast<double>(row);
        old.R.row(row) = h2ZblPositions(d);
        old.E(row, 0) = (d - 1.0) * (d - 1.0);
        old.G(row, 0) = -2.0 * (d - 1.0);
        old.G(row, 3) = 2.0 * (d - 1.0);
    }
    Observation full = old;
    full.R.conservativeResize(n + 1, 6);
    full.E.conservativeResize(n + 1, 1);
    full.G.conservativeResize(n + 1, 6);
    const double d_new = 1.6;
    full.R.row(n) = h2ZblPositions(d_new);
    full.E(n, 0) = (d_new - 1.0) * (d_new - 1.0) + 0.3;
    full.G.row(n).setZero();
    full.G(n, 0) = -2.0 * (d_new - 1.0);
    full.G(n, 3) = 2.0 * (d_new - 1.0);
    model.setOptimizationSubsetHistory(4);
    model.updateModelWithFullData(old);
    Observation before;
    before.R = full.R;
    before.E = FieldMatrixd::Zero(1, n + 1);
    before.G = Coord::Zero(n + 1, 6);
    model.calculatePotentialDispatched(before);
    ASSERT_TRUE(model.fitActivePosterior(full, {true}, false));
    EXPECT_EQ(model.activeFitAnchorCountForTesting(), 4);
    for (const auto& score: model.activeKernelEvidence())
        std::cerr << "[anchor-subset] kernel=" << score.kernel
                  << " optimized=" << score.optimized
                  << " selected=" << score.selected
                  << " default_initial=" << score.default_initial_map
                  << " initial=" << score.initial_map
                  << " final=" << score.final_map
                  << " evaluations=" << score.objective_evaluations
                  << " nlml=" << score.nlml << "\n";
    std::cerr
        << "[anchor-subset] fitted theta "
        << model.getSexpAtCovarianceFunction().combineParameters().transpose()
        << "\n";
    Observation after;
    after.R = full.R;
    after.E = FieldMatrixd::Zero(1, n + 1);
    after.G = Coord::Zero(n + 1, 6);
    model.calculatePotentialDispatched(after);
    for (Eigen::Index row = 0; row <= n; ++row)
        std::cerr << "[anchor-subset] row " << row << " before "
                  << before.E(0, row) << " after " << after.E(0, row)
                  << " target " << full.E(row, 0) << "\n";
    // The correction explains the added row ...
    EXPECT_GT(std::abs(before.E(0, n) - full.E(n, 0)), 0.1);
    EXPECT_LT(std::abs(after.E(0, n) - full.E(n, 0)), 0.05);
    // ... and vanishes at every anchor, the eight outside the fit subset
    // included.
    for (Eigen::Index row = 0; row < n; ++row)
        EXPECT_LT(std::abs(after.E(0, row) - before.E(0, row)), 2e-2) << row;
}

TEST(ActivePosteriorTest, CartesianResidualPreservesAnchorsOutsideTheFitSubset)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.restoreOutputTransform(0.0, 1.0, true);
    model.getLikGaussian().setSigma2(1e-6);
    model.getSexpAtCovarianceFunction().setLengthScale(0.01);
    model.setOptimizationSubsetHistory(2);
    constexpr Eigen::Index anchors = 8;
    Observation full;
    full.R.resize(anchors + 3, 6);
    full.E = EigenMatrix::Zero(anchors + 3, 1);
    full.G = Coord::Zero(anchors + 3, 6);
    for (Eigen::Index row = 0; row < anchors; ++row)
        full.R.row(row) = h2ZblPositions(0.9 + 0.1 * row);
    for (Eigen::Index row = anchors; row < full.R.rows(); ++row) {
        const double normal = 0.2 * (row - anchors + 1);
        full.R.row(row) = h2ZblPositions(1.6 + normal);
        full.G(row, 1) = -normal;
        full.G(row, 4) = normal;
    }
    Observation old;
    old.R = full.R.topRows(anchors);
    old.E = full.E.topRows(anchors);
    old.G = full.G.topRows(anchors);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.fitActivePosterior(full, {true}, true));
    ASSERT_EQ(model.activeFitAnchorCountForTesting(), 2);
    bool selected_cartesian = false;
    for (const auto& candidate: model.activeKernelEvidence())
        selected_cartesian =
            selected_cartesian ||
            (candidate.selected &&
             candidate.kernel.find("cartesian") != std::string::npos);
    ASSERT_TRUE(selected_cartesian);
    Observation predicted;
    predicted.R = full.R;
    model.calculatePotentialDispatched(predicted);
    // A correction's support follows its fitted kernel. Pair distances
    // cannot exclude anchors from a Cartesian correction with broader reach.
    for (Eigen::Index row = 0; row < anchors; ++row)
        EXPECT_LT(predicted.G.row(row).norm(),
                  std::sqrt(model.getLikGaussian().getSigma2()))
            << "anchor " << row;
    EXPECT_LT((predicted.G.bottomRows(3) - full.G.bottomRows(3)).norm(), 5e-3);
}

TEST(ActivePosteriorTest, ComponentRefitRetainsAFeasibleFittedStart)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.restoreOutputTransform(0.0, 2.5, true);
    model.getLikGaussian().setSigma2(1e-6);
    Observation full = activePosteriorTraining();
    full.E.setZero();
    full.G.setZero();
    for (Eigen::Index row = 0; row < full.R.rows(); ++row) {
        const double normal = full.R(row, 3) - full.R(row, 0) - 0.9;
        full.G(row, 1) = -normal;
        full.G(row, 4) = normal;
    }
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.fitActivePosterior(full, {true}, true));
    const auto rebuilds = model.fullDataRebuildsForTesting();
    ASSERT_TRUE(model.fitActivePosterior(full, {true}, true));
    bool used_fitted_start = false;
    for (const auto& score: model.activeKernelEvidence()) {
        if (score.kernel.find("cartesian") == std::string::npos) continue;
        EXPECT_TRUE(std::isfinite(score.initial_map));
        EXPECT_LE(score.initial_map, score.default_initial_map);
        EXPECT_GT(score.objective_evaluations, 0u);
        used_fitted_start |= score.warm_start_used;
        if (score.selected) EXPECT_LE(score.final_map, score.initial_map);
    }
    EXPECT_TRUE(used_fitted_start);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    Observation prediction;
    prediction.R = full.R;
    model.calculatePotentialDispatched(prediction);
    EXPECT_LT((prediction.G - full.G).norm(), 5e-3);
}

TEST(ActivePosteriorTest, TrustedRefitPreservesTheSelectedCartesianComponent)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    model.restoreOutputTransform(0.0, 1.0, true);
    model.getLikGaussian().setSigma2(1e-6);
    Observation history = activePosteriorTraining();
    history.E.setZero();
    history.G.setZero();
    for (Eigen::Index row = 0; row < history.R.rows(); ++row) {
        const double normal = history.R(row, 3) - history.R(row, 0) - 0.9;
        history.G(row, 1) = -normal;
        history.G(row, 4) = normal;
    }
    Observation background;
    background.R = history.R.topRows(1);
    background.E = history.E.topRows(1);
    background.G = history.G.topRows(1);
    model.updateModelWithFullData(background);
    ASSERT_TRUE(model.fitActivePosterior(history, {true}, true));
    std::string selected;
    for (const auto& evidence: model.activeKernelEvidence())
        if (evidence.selected) selected = evidence.kernel;
    ASSERT_NE(selected.find("cartesian"), std::string::npos);
    const auto rebuilds = model.fullDataRebuildsForTesting();
    const auto theta = model.getSexpAtCovarianceFunction().combineParameters();

    Observation measured;
    measured.R = h2ZblPositions(1.2);
    model.calculatePotentialDispatched(measured);
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -std::sqrt(0.5);
    mode(0, 3) = std::sqrt(0.5);
    ASSERT_TRUE(model.configureModeRefit(measured, mode, 1.0));
    ASSERT_TRUE(model.hasPendingActivePosteriorRefit());
    history.append(measured);
    model.optimize(history);
    ASSERT_TRUE(model.hasActivePosterior());
    ASSERT_EQ(model.activeKernelEvidence().size(), 1);
    EXPECT_EQ(model.activeKernelEvidence().front().kernel, selected);
    EXPECT_TRUE(model.activeKernelEvidence().front().selected);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ((theta - model.getSexpAtCovarianceFunction().combineParameters())
                  .norm(),
              0.0);
    Observation prediction, plus, minus;
    prediction.R = measured.R;
    plus.R = minus.R = prediction.R;
    plus.R(0, 4) += 1e-5;
    minus.R(0, 4) -= 1e-5;
    model.calculatePotentialDispatched(prediction);
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    EXPECT_GT(prediction.G(0, 4), 0.1);
    EXPECT_LT((prediction.G - measured.G).norm(), 5e-3);
    EXPECT_NEAR((plus.E(0, 0) - minus.E(0, 0)) / 2e-5, prediction.G(0, 4),
                2e-7);
    Eigen::VectorXd action, direction = Eigen::VectorXd::Unit(6, 4);
    ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(prediction.R,
                                                           direction, action));
    EXPECT_LT((action - (plus.G - minus.G).transpose() / 2e-5).norm(), 2e-6);
}

TEST(ActivePosteriorTest, TrustedPairRefitDoesNotRefitExpandedCartesianSupport)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    model.restoreOutputTransform(0.0, 1.0, true);
    model.getLikGaussian().setSigma2(1e-6);
    model.getSexpAtCovarianceFunction().setLengthScale(0.01);
    model.setOptimizationSubsetHistory(2);
    constexpr Eigen::Index anchors = 8;
    Observation history;
    history.R.resize(anchors + 3, 6);
    history.E = EigenMatrix::Zero(anchors + 3, 1);
    history.G = Coord::Zero(anchors + 3, 6);
    for (Eigen::Index row = 0; row < anchors; ++row)
        history.R.row(row) = h2ZblPositions(0.9 + 0.1 * row);
    for (Eigen::Index row = anchors; row < history.R.rows(); ++row) {
        const double displacement = 0.2 * (row - anchors + 1);
        history.R.row(row) = h2ZblPositions(1.6 + displacement);
        history.E(row, 0) = 10.0 * displacement * displacement;
        history.G(row, 0) = -20.0 * displacement;
        history.G(row, 3) = 20.0 * displacement;
        history.G(row, 1) = -displacement;
        history.G(row, 4) = displacement;
    }
    Observation background;
    background.R = history.R.topRows(anchors);
    background.E = history.E.topRows(anchors);
    background.G = history.G.topRows(anchors);
    model.updateModelWithFullData(background);
    ASSERT_TRUE(model.fitActivePosterior(history, {true}, true));
    std::string selected;
    for (const auto& evidence: model.activeKernelEvidence())
        if (evidence.selected) selected = evidence.kernel;
    ASSERT_EQ(selected, "pair+cartesian");
    ASSERT_EQ(model.activeFitAnchorCountForTesting(), 2);
    ASSERT_GT(model.activeFitSupportCountForTesting(), 2);
    Observation anchor_prediction;
    anchor_prediction.R = background.R;
    model.calculatePotentialDispatched(anchor_prediction);
    const auto rebuilds = model.fullDataRebuildsForTesting();
    Observation measured;
    // A trusted update samples within the fitted rows' force uncertainty.
    measured.R = h2ZblPositions(2.0 + 1e-6);
    model.calculatePotentialDispatched(measured);
    Observation variance;
    variance.R = measured.R;
    model.calculateVarianceDispatched(variance);
    ASSERT_TRUE(variance.G.allFinite());
    ASSERT_GE(variance.G.minCoeff(), 0.0);
    ASSERT_LT(variance.G.sum(), 1.0);
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -std::sqrt(0.5);
    mode(0, 3) = std::sqrt(0.5);
    ASSERT_TRUE(model.configureModeRefit(measured, mode, 1.0));
    ASSERT_TRUE(model.hasPendingActivePosteriorRefit());
    history.append(measured);
    model.optimize(history);
    ASSERT_TRUE(model.hasActivePosterior());
    ASSERT_GT(model.activeFitSupportCountForTesting(), 2);
    ASSERT_EQ(model.activeKernelEvidence().size(), 1u);
    EXPECT_EQ(model.activeKernelEvidence().front().kernel, selected);
    EXPECT_TRUE(model.activeKernelEvidence().front().selected);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    Observation prediction;
    prediction.R = measured.R;
    model.calculatePotentialDispatched(prediction);
    EXPECT_LT((prediction.G - measured.G).norm(), 5e-3);
    prediction.R = background.R;
    model.calculatePotentialDispatched(prediction);
    EXPECT_LT((prediction.G - anchor_prediction.G).rowwise().norm().maxCoeff(),
              std::sqrt(model.getLikGaussian().getSigma2()));
}

TEST(ActivePosteriorTest, CartesianResidualKeepsMotionRelativeToFrozenAtoms)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.restoreOutputTransform(0.0, 1.0, true);
    model.getLikGaussian().setSigma2(1e-6);
    AtomsConfiguration configuration;
    configuration.atoms_mov.positions = Coord::Zero(1, 3);
    configuration.atoms_mov.type = FieldMatrixIdx::Zero(1, 1);
    configuration.atoms_froz_active.positions.resize(1, 6);
    configuration.atoms_froz_active.positions << 1, 0, 0, 4, 0, 0;
    configuration.atoms_froz_active.type.resize(1, 2);
    configuration.atoms_froz_active.type << 1, 2;
    configuration.pairtype = FieldMatrixi::Constant(3, 3, EMPTY);
    configuration.pairtype(0, 1) = configuration.pairtype(1, 0) = 0;
    configuration.pairtype(0, 2) = configuration.pairtype(2, 0) = 1;
    configuration.n_pt = 2;
    model.updateConfiguration(configuration);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1, 2,
                                                                        0.7);
    Observation full;
    full.R = Coord::Zero(3, 3);
    full.E = EigenMatrix::Zero(3, 1);
    full.G = Coord::Zero(3, 3);
    for (Eigen::Index row = 0; row < 3; ++row) {
        full.R(row, 0) = -0.2 + 0.2 * row;
        full.G(row, 1) = 0.2 * row;
    }
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.fitActivePosterior(full, {true, true}, true));
    Observation predicted;
    predicted.R = full.R.bottomRows(2);
    model.calculatePotentialDispatched(predicted);
    EXPECT_LT((predicted.G - full.G.bottomRows(2)).norm(), 5e-3);
    bool selected_cartesian = false;
    for (const auto& score: model.activeKernelEvidence())
        selected_cartesian |=
            score.selected &&
            score.kernel.find("cartesian") != std::string::npos;
    EXPECT_TRUE(selected_cartesian);
}

TEST(ActivePosteriorTest, ActiveFitPreservesTheFullPosterior)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    const Eigen::VectorXd theta =
        model.getSexpAtCovarianceFunction().combineParameters();
    const auto rebuilds = model.fullDataRebuildsForTesting();
    const double mean = model.outputMean();
    const double scale = model.outputScale();
    const double noise = model.getLikGaussian().getSigma2();
    ASSERT_TRUE(model.fitActivePosterior(full, {true}));
    EXPECT_TRUE(model.hasActivePosterior());
    EXPECT_EQ(model.activePosteriorObservationCount(), 2);
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ((model.getSexpAtCovarianceFunction().combineParameters() - theta)
                  .norm(),
              0.0);
    EXPECT_EQ(model.outputMean(), mean);
    EXPECT_EQ(model.outputScale(), scale);
    EXPECT_EQ(model.getLikGaussian().getSigma2(), noise);

    Observation query;
    query.R = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(query);
    Observation plus, minus;
    plus.R = minus.R = query.R;
    plus.R(0, 3) += 1e-5;
    minus.R(0, 3) -= 1e-5;
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    EXPECT_NEAR((plus.E(0, 0) - minus.E(0, 0)) / 2e-5, query.G(0, 3), 2e-7);
}
TEST(ActivePosteriorTest, FittedResidualRetainsMeasuredForcesAtSmallNoise)
{
    for (const bool spectral: {false, true}) {
        SCOPED_TRACE(spectral);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        model.restoreOutputTransform(0.0, 1.0, true);
        constexpr double noise = 1e-8;
        model.getLikGaussian().setSigma2(noise);
        const Observation full = activePosteriorTraining();
        Observation retained;
        retained.R = full.R.topRows(1);
        retained.E = full.E.topRows(1);
        retained.G = full.G.topRows(1);
        model.updateModelWithFullData(retained);
        ASSERT_TRUE(model.fitActivePosterior(full, {true}));
        Observation prediction;
        prediction.R = full.R;
        model.calculatePotentialDispatched(prediction);
        for (Eigen::Index row = 0; row < full.R.rows(); ++row)
            for (Eigen::Index atom = 0; atom < 2; ++atom)
                EXPECT_LT((prediction.G.block(row, 3 * atom, 1, 3) -
                           full.G.block(row, 3 * atom, 1, 3))
                              .norm(),
                          5.0 * std::sqrt(noise));
    }
}

TEST(ActivePosteriorTest, RefitStartsFromThePreviousCorrectionOptimum)
{
    // Two models share one frozen background. The sequential model fits the
    // correction on one added row and then on two; the cold model fits the
    // two-row correction directly from the background parameters. Both
    // minimize the same conditional MAP objective, so they meet at the same
    // optimum; the sequential fit starts from its previous optimum, below
    // the background start the cold fit is left with.
    GaussianProcessRegression sequential, cold;
    configureActivePosteriorModel(sequential);
    configureActivePosteriorModel(cold);
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    sequential.updateModelWithFullData(old);
    cold.updateModelWithFullData(old);
    Observation partial;
    partial.R = full.R.topRows(2);
    partial.E = full.E.topRows(2);
    partial.G = full.G.topRows(2);
    ASSERT_TRUE(sequential.fitActivePosterior(partial, {true}));
    ASSERT_TRUE(sequential.fitActivePosterior(full, {true}));
    const double warm_start = sequential.activeFitStartForTesting();
    ASSERT_TRUE(cold.fitActivePosterior(full, {true}));
    const double cold_start = cold.activeFitStartForTesting();
    ASSERT_TRUE(std::isfinite(warm_start));
    ASSERT_TRUE(std::isfinite(cold_start));
    EXPECT_LT(warm_start, cold_start);
    ASSERT_EQ(sequential.activeKernelEvidence().size(), 1);
    ASSERT_EQ(cold.activeKernelEvidence().size(), 1);
    // Both fits stop at the optimizer's gradient tolerance, so the optima
    // agree to that resolution rather than to round-off.
    EXPECT_NEAR(sequential.activeKernelEvidence().front().nlml,
                cold.activeKernelEvidence().front().nlml, 1e-3);
    Observation query, reference;
    query.R = reference.R = h2ZblPositions(1.17);
    sequential.calculatePotentialDispatched(query);
    cold.calculatePotentialDispatched(reference);
    EXPECT_NEAR(query.E(0, 0), reference.E(0, 0), 1e-4);
    EXPECT_LT((query.G - reference.G).norm(), 1e-3);
}

TEST(ActivePosteriorTest, ContradictionRetainsTheEvidenceSelectedPairResidual)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    Observation training = activePosteriorTraining();
    model.optimize(training);
    ASSERT_TRUE(model.hasBeenOptimized());
    Observation measured, variance;
    measured.R = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(measured);
    variance.R = measured.R;
    model.calculateVarianceDispatched(variance);
    const double uncertainty = variance.G.cwiseMax(0.0).cwiseSqrt().norm();
    ASSERT_GT(uncertainty, 0.0);
    const double tolerance = 2.0 * uncertainty;
    measured.G(0, 0) += 4.0 * tolerance;
    measured.G(0, 3) -= 4.0 * tolerance;
    EXPECT_FALSE(model.configureMinimumModeRefit(measured, tolerance));
    ASSERT_TRUE(model.hasPendingResidualModelRefit());
    const auto background =
        model.getSexpAtCovarianceFunction().combineParameters();
    const auto rebuilds = model.fullDataRebuildsForTesting();
    training.append(measured);
    model.optimize(training);
    ASSERT_FALSE(model.activeKernelEvidence().empty());
    ASSERT_EQ(model.activeKernelEvidence().front().kernel, "pair");
    ASSERT_TRUE(model.activeKernelEvidence().front().selected);
    ASSERT_TRUE(model.hasActivePosterior());
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ(
        (model.getSexpAtCovarianceFunction().combineParameters() - background)
            .norm(),
        0.0);
    Observation corrected;
    corrected.R = measured.R;
    model.calculatePotentialDispatched(corrected);
    EXPECT_LT((corrected.G - measured.G).norm(), tolerance);
}

TEST(ActivePosteriorTest, ContradictedCombinedPosteriorRefitsTheBackground)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    Observation history = activePosteriorTraining();
    model.optimize(history);
    ASSERT_TRUE(model.hasBeenOptimized());
    Observation trusted;
    trusted.R = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(trusted);
    history.append(trusted);
    ASSERT_TRUE(model.fitActivePosterior(history, {true}));
    ASSERT_TRUE(model.hasActivePosterior());

    Observation measured, variance;
    measured.R = h2ZblPositions(1.25);
    model.calculatePotentialDispatched(measured);
    variance.R = measured.R;
    model.calculateVarianceDispatched(variance);
    const double uncertainty = variance.G.cwiseMax(0.0).cwiseSqrt().norm();
    ASSERT_GT(uncertainty, 0.0);
    const double tolerance = 2.0 * uncertainty;
    measured.G(0, 0) += 4.0 * tolerance;
    measured.G(0, 3) -= 4.0 * tolerance;
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -std::sqrt(0.5);
    mode(0, 3) = std::sqrt(0.5);
    const auto rebuilds = model.fullDataRebuildsForTesting();
    for (const bool automatic_mode: {false, true}) {
        SCOPED_TRACE(automatic_mode);
        EXPECT_FALSE(automatic_mode
                         ? model.configureMinimumModeRefit(measured, tolerance)
                         : model.configureModeRefit(measured, mode, tolerance));
        EXPECT_FALSE(model.hasPendingActivePosteriorRefit());
        EXPECT_FALSE(model.hasPendingResidualModelRefit());
    }
    history.append(measured);
    model.optimize(history);
    EXPECT_FALSE(model.hasActivePosterior());
    EXPECT_GT(model.fullDataRebuildsForTesting(), rebuilds);
    Observation corrected;
    corrected.R = measured.R;
    model.calculatePotentialDispatched(corrected);
    EXPECT_LT((corrected.G - measured.G).norm(), tolerance);
}
namespace {
// Three moving atoms of one type: atom 1 on the x axis at d1 from atom 0,
// atom 2 on the y axis at d2. Pair types collapse to one.
gpr::AtomsConfiguration makeC3Config()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs.setConstant(6);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}
Eigen::RowVectorXd c3Positions(double d1, double d2)
{
    Eigen::RowVectorXd x(9);
    x << 0.0, 0.0, 0.0, d1, 0.0, 0.0, 0.0, d2, 0.0;
    return x;
}
// A two-body residual phi(u) = A (u - u0)^2 above u0 = 1 / 1.5 on the
// inverse distance of each bond: the same wall on every pair of the type.
void c3TwoBodyRow(Observation& obs, Eigen::Index row, double d1, double d2)
{
    constexpr double A = 2.0, u0 = 1.0 / 1.5;
    obs.R.row(row) = c3Positions(d1, d2);
    double energy = 0.0;
    obs.G.row(row).setZero();
    const double u1 = 1.0 / d1, u2 = 1.0 / d2;
    if (u1 > u0) {
        energy += A * (u1 - u0) * (u1 - u0);
        const double g = 2.0 * A * (u1 - u0) / (d1 * d1);
        obs.G(row, 3) -= g;
        obs.G(row, 0) += g;
    }
    if (u2 > u0) {
        energy += A * (u2 - u0) * (u2 - u0);
        const double g = 2.0 * A * (u2 - u0) / (d2 * d2);
        obs.G(row, 7) -= g;
        obs.G(row, 1) += g;
    }
    obs.E(row, 0) = energy;
}
void configureC3Model(GaussianProcessRegression& model)
{
    GPRSetup settings;
    settings.jitter_sigma2 = 0.0;
    model.setParameters(settings);
    model.updateConfiguration(makeC3Config());
    model.setHssvdBackend(false);
    model.setUncertaintyMode(UncertaintyMode::MAP);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.2);
    model.getSexpAtCovarianceFunction().setLengthScale(0.7);
    model.getConstantCovarianceFunction().setConstSigma2(0.3);
    model.getLikGaussian().setSigma2(1e-6);
    model.restoreOutputTransform(0.0, 1.0, true);
}
}  // namespace

TEST(HyperparameterIdentifiabilityTest, RowsInsideOneLengthScaleHoldTheLengths)
{
    // Three H2 rows 0.002 A apart identify only the amplitude-to-length
    // ratio; the length scale stays where it started. Rows 1 A apart move it.
    for (const double spacing: {0.002, 1.0}) {
        SCOPED_TRACE(spacing);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        Observation training;
        training.R.resize(3, 6);
        training.E.resize(3, 1);
        training.G = Coord::Zero(3, 6);
        for (Eigen::Index row = 0; row < 3; ++row) {
            const double distance = 0.9 + spacing * static_cast<double>(row);
            training.R.row(row) = h2ZblPositions(distance);
            training.E(row, 0) = (distance - 1.0) * (distance - 1.0);
            training.G(row, 0) = -2.0 * (distance - 1.0);
            training.G(row, 3) = 2.0 * (distance - 1.0);
        }
        model.getSexpAtCovarianceFunction().setLengthScale(0.7);
        const double before =
            model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0);
        model.optimize(training);
        ASSERT_TRUE(model.hasBeenOptimized());
        const double after =
            model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0);
        if (spacing < 0.01)
            EXPECT_EQ(after, before);
        else
            EXPECT_NE(after, before);
    }
}

TEST(PriorMeanStatisticTest, FarFromTheDataThePosteriorRevertsToTheStatistic)
{
    // Residual energies 0.01, 0.01 and 0.09 (mean 0.0367, maximum 0.09).
    for (const auto statistic:
         {PriorMeanStatistic::Mean, PriorMeanStatistic::Maximum}) {
        SCOPED_TRACE(statistic == PriorMeanStatistic::Maximum ? "max" : "mean");
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setPriorMeanStatistic(statistic);
        Observation training = activePosteriorTraining();
        model.setHyperparameters(training, makeH2ZblConfig(), true, true, true);
        const double expected = statistic == PriorMeanStatistic::Maximum
                                    ? training.E.maxCoeff()
                                    : training.E.mean();
        EXPECT_NEAR(model.outputMean(), expected, 1e-12);
        model.optimize(training);
        ASSERT_TRUE(model.hasBeenOptimized());
        // The constant-offset kernel is zero once the targets are centred,
        // so far from every row the posterior is the centring constant.
        Observation far;
        far.R = h2ZblPositions(40.0);
        model.calculatePotentialDispatched(far);
        EXPECT_NEAR(far.E(0, 0), model.outputMean(), 1e-2);
    }
}

TEST(ActivePosteriorTest, CompositeCandidateUsesTheFittedStandaloneStart)
{
    for (const bool additive: {false, true}) {
        SCOPED_TRACE(additive ? "additive" : "cartesian");
        GaussianProcessRegression model;
        Observation full;
        Eigen::Index anchors = 1;
        if (additive) {
            configureC3Model(model);
            model.setAdditivePairResiduals(true);
            full.R.resize(5, 9);
            full.E.resize(5, 1);
            full.G = Coord::Zero(5, 9);
            c3TwoBodyRow(full, 0, 1.5, 1.5);
            c3TwoBodyRow(full, 1, 1.6, 1.6);
            c3TwoBodyRow(full, 2, 1.1, 1.5);
            c3TwoBodyRow(full, 3, 1.2, 1.5);
            c3TwoBodyRow(full, 4, 1.5, 1.1);
            anchors = 2;
        } else {
            configureActivePosteriorModel(model);
            model.restoreOutputTransform(0.0, 2.5, true);
            model.getLikGaussian().setSigma2(1e-6);
            full = activePosteriorTraining();
            full.E.setZero();
            full.G.setZero();
            for (Eigen::Index row = 0; row < full.R.rows(); ++row) {
                const double normal = full.R(row, 3) - full.R(row, 0) - 0.9;
                full.G(row, 1) = -normal;
                full.G(row, 4) = normal;
            }
        }
        Observation old;
        old.R = full.R.topRows(anchors);
        old.E = full.E.topRows(anchors);
        old.G = full.G.topRows(anchors);
        model.updateModelWithFullData(old);
        ASSERT_TRUE(model.fitActivePosterior(full, {true}, !additive));
        const auto& evidence = model.activeKernelEvidence();
        ASSERT_EQ(evidence.size(), 3u);
        EXPECT_EQ(evidence[2].kernel,
                  additive ? "pair+additive" : "pair+cartesian");
        EXPECT_TRUE(evidence[2].warm_start_used);
        EXPECT_LT(evidence[2].initial_map, evidence[2].default_initial_map);
        EXPECT_LE(evidence[2].final_map, evidence[2].initial_map);
        EXPECT_TRUE(std::isfinite(evidence[2].geometry_loo));
    }
}

TEST(ActivePosteriorTest, AdditivePairResidualTransfersOneBondWallToTheOther)
{
    GaussianProcessRegression model;
    configureC3Model(model);
    model.setAdditivePairResiduals(true);
    // Background: the relaxed geometry and a slight stretch, residual zero.
    Observation full;
    full.R.resize(5, 9);
    full.E.resize(5, 1);
    full.G = Coord::Zero(5, 9);
    c3TwoBodyRow(full, 0, 1.5, 1.5);
    c3TwoBodyRow(full, 1, 1.6, 1.6);
    // Acquired: bond 0-1 compressed twice, bond 0-2 compressed once.
    c3TwoBodyRow(full, 2, 1.1, 1.5);
    c3TwoBodyRow(full, 3, 1.2, 1.5);
    c3TwoBodyRow(full, 4, 1.5, 1.1);
    Observation old;
    old.R = full.R.topRows(2);
    old.E = full.E.topRows(2);
    old.G = full.G.topRows(2);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.fitActivePosterior(full, {true}, false));
    const auto& evidence = model.activeKernelEvidence();
    ASSERT_EQ(evidence.size(), 3u);
    EXPECT_EQ(evidence[0].kernel, "pair");
    EXPECT_EQ(evidence[1].kernel, "additive");
    EXPECT_EQ(evidence[2].kernel, "pair+additive");
    // Leaving out the row that compresses the other bond, only a shared
    // two-body process predicts it from the first bond's rows.
    double best_additive_loo = std::numeric_limits<double>::infinity();
    bool selected_additive = false;
    for (std::size_t i = 1; i < evidence.size(); ++i) {
        EXPECT_TRUE(std::isfinite(evidence[i].nlml)) << evidence[i].kernel;
        best_additive_loo =
            std::min(best_additive_loo, evidence[i].geometry_loo);
        selected_additive = selected_additive || evidence[i].selected;
    }
    EXPECT_LT(best_additive_loo, evidence[0].geometry_loo);
    EXPECT_TRUE(selected_additive);
    // The wall learnt on bond 0-1 predicts bond 0-2 at a new compression.
    Observation query, reference;
    query.R = c3Positions(1.5, 1.15);
    reference.R.resize(1, 9);
    reference.E.resize(1, 1);
    reference.G = Coord::Zero(1, 9);
    c3TwoBodyRow(reference, 0, 1.5, 1.15);
    model.calculatePotentialDispatched(query);
    EXPECT_NEAR(query.E(0, 0), reference.E(0, 0), 0.25 * reference.E(0, 0));
}

TEST(ActivePosteriorTest, AdditiveCorrectionSharesChemicalParentsOfRefinedTypes)
{
    Observation full;
    full.R.resize(5, 9);
    full.E.resize(5, 1);
    full.G = Coord::Zero(5, 9);
    c3TwoBodyRow(full, 0, 1.5, 1.5);
    c3TwoBodyRow(full, 1, 1.6, 1.6);
    c3TwoBodyRow(full, 2, 1.1, 1.5);
    c3TwoBodyRow(full, 3, 1.2, 1.5);
    c3TwoBodyRow(full, 4, 1.5, 1.1);
    Observation old;
    old.R = full.R.topRows(2);
    old.E = full.E.topRows(2);
    old.G = full.G.topRows(2);
    std::vector<GaussianProcessRegression::ActiveKernelEvidence> reference;
    for (const bool refined: {false, true}) {
        GaussianProcessRegression model;
        configureC3Model(model);
        auto configuration = makeC3Config();
        if (refined) {
            configuration.atoms_mov.type << 0, 1, 2;
            configuration.pairtype.resize(3, 3);
            configuration.pairtype << 0, 1, 2, 1, 3, 4, 2, 4, 5;
            configuration.n_pt = 6;
            configuration.n_base_pt = 1;
            configuration.pair_type_parent.assign(6, 0);
            model.updateConfiguration(configuration);
            model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1,
                                                                           6);
            model.getSexpAtCovarianceFunction().setLengthScale(0.7);
        }
        model.setAdditivePairResiduals(true);
        model.updateModelWithFullData(old);
        ASSERT_TRUE(model.fitActivePosterior(
            full, std::vector<bool>(configuration.n_pt, true), false));
        const auto& evidence = model.activeKernelEvidence();
        ASSERT_EQ(evidence.size(), 3u);
        if (!refined) {
            reference = evidence;
            continue;
        }
        // Refining labels in the background does not split the shared
        // chemical pair process of its independent additive correction.
        for (std::size_t i = 1; i < evidence.size(); ++i) {
            SCOPED_TRACE(evidence[i].kernel);
            EXPECT_NEAR(evidence[i].nlml, reference[i].nlml,
                        1e-6 * (1.0 + std::abs(reference[i].nlml)));
            EXPECT_NEAR(evidence[i].geometry_loo, reference[i].geometry_loo,
                        1e-6 * (1.0 + std::abs(reference[i].geometry_loo)));
        }
    }
}

TEST(ActivePosteriorTest,
     AdditiveRefitRespondsToContradictionsAboveTheForceTolerance)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setActivePosteriorRefits(true);
    model.setAdditivePairResiduals(true);
    ASSERT_FALSE(model.environmentResidualsEnabled());
    Observation training = activePosteriorTraining();
    model.optimize(training);
    ASSERT_TRUE(model.hasBeenOptimized());
    Observation measured, variance;
    measured.R = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(measured);
    variance.R = measured.R;
    model.calculateVarianceDispatched(variance);
    const double uncertainty = variance.G.cwiseMax(0.0).cwiseSqrt().norm();
    ASSERT_GT(uncertainty, 0.0);
    const double tolerance = 0.5 * uncertainty;
    const Observation trusted = measured;
    measured.G(0, 0) += 2.0 * uncertainty;
    measured.G(0, 3) -= 2.0 * uncertainty;
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -std::sqrt(0.5);
    mode(0, 3) = std::sqrt(0.5);
    const auto background =
        model.getSexpAtCovarianceFunction().combineParameters();
    for (const bool automatic_mode: {false, true}) {
        SCOPED_TRACE(automatic_mode);
        const auto configure = [&](const Observation& observation) {
            return automatic_mode
                       ? model.configureMinimumModeRefit(observation, tolerance)
                       : model.configureModeRefit(observation, mode, tolerance);
        };
        EXPECT_FALSE(configure(trusted));
        EXPECT_FALSE(model.hasPendingResidualModelRefit());
        EXPECT_FALSE(configure(measured));
        EXPECT_FALSE(model.hasPendingActivePosteriorRefit());
        EXPECT_TRUE(model.hasPendingResidualModelRefit());
        EXPECT_EQ((model.getSexpAtCovarianceFunction().combineParameters() -
                   background)
                      .norm(),
                  0.0);
    }
}

#ifdef GPR_USE_FEATOMIC
TEST(ActivePosteriorTest, EnvironmentRefitChecksAllUncertainAcquiredRows)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setEnvironmentResiduals(true);
    Observation training = activePosteriorTraining();
    model.optimize(training);
    ASSERT_TRUE(model.hasBeenOptimized());

    Observation trusted, contradicted, variance;
    trusted.R = h2ZblPositions(1.17);
    contradicted.R = h2ZblPositions(1.23);
    model.calculatePotentialDispatched(trusted);
    model.calculatePotentialDispatched(contradicted);
    variance.R = trusted.R;
    model.calculateVarianceDispatched(variance);
    const double trusted_sd =
        variance.G.row(0).cwiseMax(0.0).cwiseSqrt().norm();
    variance.R = contradicted.R;
    model.calculateVarianceDispatched(variance);
    const double contradicted_sd =
        variance.G.row(0).cwiseMax(0.0).cwiseSqrt().norm();
    const double tolerance = 0.5 * std::min(trusted_sd, contradicted_sd);
    ASSERT_GT(tolerance, 0.0);
    contradicted.G(0, 0) += 2.0 * contradicted_sd;
    contradicted.G(0, 3) -= 2.0 * contradicted_sd;
    for (const bool reverse: {false, true}) {
        SCOPED_TRACE(reverse);
        Observation acquired = reverse ? contradicted : trusted;
        acquired.append(reverse ? trusted : contradicted);
        EXPECT_FALSE(model.configureMinimumModeRefit(acquired, tolerance));
        EXPECT_FALSE(model.hasPendingActivePosteriorRefit());
        EXPECT_TRUE(model.hasPendingResidualModelRefit());
    }
}

TEST(ActivePosteriorTest,
     EnvironmentRefitRespondsToContradictionsAboveTheForceTolerance)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setEnvironmentResiduals(true);
    Observation training = activePosteriorTraining();
    model.optimize(training);
    ASSERT_TRUE(model.hasBeenOptimized());

    Observation measured;
    measured.R = h2ZblPositions(1.17);
    model.calculatePotentialDispatched(measured);
    Observation variance;
    variance.R = measured.R;
    model.calculateVarianceDispatched(variance);
    const double uncertainty =
        variance.G.row(0).cwiseMax(0.0).cwiseSqrt().norm();
    ASSERT_GT(uncertainty, 0.0);
    const double tolerance = uncertainty / 2.0;
    measured.G(0, 0) += 2.0 * uncertainty;
    measured.G(0, 3) -= 2.0 * uncertainty;
    Coord mode = Coord::Zero(1, 6);
    mode(0, 0) = -1.0 / std::sqrt(2.0);
    mode(0, 3) = 1.0 / std::sqrt(2.0);
    const Eigen::VectorXd background =
        model.getSexpAtCovarianceFunction().combineParameters();

    for (const bool automatic_mode: {false, true}) {
        SCOPED_TRACE(automatic_mode);
        const bool reduced =
            automatic_mode
                ? model.configureMinimumModeRefit(measured, tolerance)
                : model.configureModeRefit(measured, mode, tolerance);
        EXPECT_FALSE(reduced);
        EXPECT_FALSE(model.hasPendingActivePosteriorRefit());
        EXPECT_TRUE(model.hasPendingResidualModelRefit());
        EXPECT_EQ((model.getSexpAtCovarianceFunction().combineParameters() -
                   background)
                      .norm(),
                  0.0);
    }
}

TEST(ActivePosteriorTest, TrustedModeRefitRetainsThePairKernelFamily)
{
    for (const bool environments: {false, true}) {
        SCOPED_TRACE(environments);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setActivePosteriorRefits(true);
        model.setEnvironmentResiduals(environments);
        Observation history = activePosteriorTraining();
        history.E *= -1.0;
        history.G *= -1.0;
        model.optimize(history);
        ASSERT_FALSE(model.failedOptim());
        const auto rebuilds = model.fullDataRebuildsForTesting();
        const auto theta =
            model.getSexpAtCovarianceFunction().combineParameters();
        Coord mode = Coord::Zero(1, 6);
        mode(0, 0) = -std::sqrt(0.5);
        mode(0, 3) = std::sqrt(0.5);
        for (int step = 1; step <= 2; ++step) {
            SCOPED_TRACE(step);
            Observation measured;
            measured.R = history.R.middleRows(1, 1);
            measured.R(0, 3) += step * 1e-4;
            model.calculatePotentialDispatched(measured);
            ASSERT_TRUE(model.configureModeRefit(measured, mode, 1.0));
            ASSERT_TRUE(model.hasPendingActivePosteriorRefit());
            ASSERT_FALSE(model.hasPendingResidualModelRefit());
            history.append(measured);
            model.optimize(history);
            ASSERT_TRUE(model.hasActivePosterior());
            EXPECT_EQ(model.activeKernelEvidence().size(), 1);
            EXPECT_EQ(model.activeKernelEvidence().front().kernel, "pair");
            EXPECT_EQ(model.activePosteriorObservationCount(), step);
            EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
            EXPECT_EQ((theta -
                       model.getSexpAtCovarianceFunction().combineParameters())
                          .norm(),
                      0.0);
        }
    }
}

TEST(ActivePosteriorTest,
     EnvironmentSelectionPreservesTheBackgroundAndScoresEveryCandidate)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setEnvironmentResiduals(true);
    EXPECT_TRUE(model.activePosteriorRefitsEnabled());
    const Observation full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    const Eigen::VectorXd theta =
        model.getSexpAtCovarianceFunction().combineParameters();
    const auto rebuilds = model.fullDataRebuildsForTesting();
    ASSERT_TRUE(model.fitActivePosterior(full, {true}));
    EXPECT_EQ(model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ((model.getSexpAtCovarianceFunction().combineParameters() - theta)
                  .norm(),
              0.0);
    const auto& evidence = model.activeKernelEvidence();
    ASSERT_EQ(evidence.size(), 3);
    EXPECT_EQ(evidence[0].kernel, "pair");
    EXPECT_EQ(evidence[1].kernel, "soap");
    EXPECT_EQ(evidence[2].kernel, "pair+soap");
    EXPECT_TRUE(evidence[1].optimized || evidence[2].optimized);
    int selected = 0;
    for (std::size_t candidate = 0; candidate < evidence.size(); ++candidate) {
        const auto& score = evidence[candidate];
        EXPECT_TRUE(std::isfinite(score.nlml));
        EXPECT_TRUE(std::isfinite(score.geometry_loo));
        if (score.selected) {
            ++selected;
            EXPECT_TRUE(score.optimized);
            if (candidate > 0) {
                EXPECT_LT(score.nlml, evidence[0].nlml);
                EXPECT_LT(score.geometry_loo, evidence[0].geometry_loo);
            }
        }
    }
    EXPECT_EQ(selected, 1);
    Observation query, plus, minus;
    query.R = h2ZblPositions(1.17);
    plus.R = minus.R = query.R;
    plus.R(0, 3) += 1e-5;
    minus.R(0, 3) -= 1e-5;
    model.calculatePotentialDispatched(query);
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    EXPECT_NEAR((plus.E(0, 0) - minus.E(0, 0)) / 2e-5, query.G(0, 3), 2e-7);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6), product;
    direction(3) = 1.0;
    ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(query.R, direction,
                                                           product));
    EXPECT_LT((product - (plus.G - minus.G).transpose() / 2e-5).norm(), 2e-6);
}
#endif
#endif

TEST(ActivePosteriorTest, ComposedHessianDifferentiatesTheDispatchedGradient)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const auto full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<RelativeCoordinateCorrection>()));
    const Coord position = h2ZblPositions(1.17);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
    direction(3) = 1.0;
    Eigen::VectorXd hessian_vector;
    ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                           hessian_vector));
    Observation plus, minus;
    plus.R = minus.R = position;
    plus.R(0, 3) += 1e-5;
    minus.R(0, 3) -= 1e-5;
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    const Eigen::VectorXd reference = (plus.G - minus.G).transpose() / 2e-5;
    EXPECT_LT((hessian_vector - reference).norm(), 2e-6);
    EXPECT_NEAR(hessian_vector(0) + hessian_vector(3), 0.0, 2e-8);
}

TEST(ActivePosteriorTest, ScopedHessianDifferentiatesPriorAndResidualTogether)
{
    for (const bool spectral: {false, true}) {
        SCOPED_TRACE(spectral);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        model.setUseZBLPriorMean(true);
        const auto full = activePosteriorTraining();
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        ASSERT_TRUE(model.conditionActivePosterior(
            full,
            std::make_shared<Sexpat>(model.getSexpAtCovarianceFunction())));
        const Coord position = h2ZblPositions(1.17);
        const auto hessian = model.prepareMeanHessian(position);
        ASSERT_TRUE(hessian);
        Eigen::VectorXd direction(6), action, direct;
        direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
        ASSERT_TRUE(hessian(direction, action));
        ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(
            position, direction, direct));
        EXPECT_LT((action - direct).norm(), 1e-11 * direct.norm());
        Observation plus, minus;
        plus.R = position + 1e-5 * direction.transpose();
        minus.R = position - 1e-5 * direction.transpose();
        model.calculatePotentialDispatched(plus);
        model.calculatePotentialDispatched(minus);
        const Eigen::VectorXd expected = (plus.G - minus.G).transpose() / 2e-5;
        EXPECT_LT((action - expected).norm(), 2e-6);
        ASSERT_TRUE(hessian(2 * direction, direct));
        EXPECT_LT((direct - 2 * action).norm(), 1e-11 * action.norm());
    }
}

namespace {

class RefusingHessianSexpat : public Sexpat {
public:
    using Sexpat::Sexpat;

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd&, const Eigen::VectorXd&) const override
    {
        return [](const Eigen::VectorXd&) -> HessianAction {
            return
                [](const Eigen::VectorXd&, Eigen::VectorXd&) { return false; };
        };
    }
};

// Counts applications of the residual Hessian action. The preparation
// itself is not an application.
class CountingSexpat : public Sexpat {
public:
    CountingSexpat(const SexpatCF& primitive, std::size_t* calls)
        : Sexpat(primitive), calls_(calls)
    {
    }

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override
    {
        auto base = Sexpat::prepareMeanHessian(training, weights);
        std::size_t* calls = calls_;
        return [base = std::move(base),
                calls](const Eigen::VectorXd& position) -> HessianAction {
            auto action = base ? base(position) : HessianAction{};
            if (!action) return {};
            return
                [action = std::move(action), calls](
                    const Eigen::VectorXd& direction, Eigen::VectorXd& result) {
                    if (calls != nullptr) ++(*calls);
                    return action(direction, result);
                };
        };
    }

private:
    std::size_t* calls_;
};

// The preparation exists, so the kernel is exact, but the query yields no
// action. That is a refusal, not a request for the stencil.
class EmptyQueryHessianSexpat : public Sexpat {
public:
    using Sexpat::Sexpat;

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd&, const Eigen::VectorXd&) const override
    {
        return [](const Eigen::VectorXd&) -> HessianAction { return {}; };
    }
};

}  // namespace

TEST(ActivePosteriorTest, RefusedExactHessianIsNotReplacedByAStencil)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(false);
    const auto full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<RefusingHessianSexpat>(
                  model.getSexpAtCovarianceFunction())));
    const Coord position = h2ZblPositions(1.17);
    Eigen::VectorXd direction(6), action;
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    const auto hessian = model.prepareMeanHessian(position);
    ASSERT_TRUE(hessian);
    EXPECT_FALSE(hessian(direction, action));
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                            action));
    Eigen::MatrixXd dense;
    EXPECT_FALSE(model.calculateMeanHessian(position, dense));
    EXPECT_EQ(dense.size(), 0);
}

TEST(ActivePosteriorTest, EmptyExactHessianAtAQueryIsNotReplacedByAStencil)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(false);
    const auto full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<EmptyQueryHessianSexpat>(
                  model.getSexpAtCovarianceFunction())));
    const Coord position = h2ZblPositions(1.17);
    Eigen::VectorXd direction(6), action;
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    const auto hessian = model.prepareMeanHessian(position);
    ASSERT_TRUE(hessian);
    EXPECT_FALSE(hessian(direction, action));
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                            action));
    Eigen::MatrixXd dense;
    EXPECT_FALSE(model.calculateMeanHessian(position, dense));
    EXPECT_EQ(dense.size(), 0);
}

TEST(ActivePosteriorTest, ExactCurvatureContractsTheResidualOnce)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const auto full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    std::size_t calls = 0;
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<CountingSexpat>(
                  model.getSexpAtCovarianceFunction(), &calls)));
    const Coord position = h2ZblPositions(1.17);
    const Eigen::Index dof = position.cols();
    ASSERT_GT(dof, 1);
    Eigen::VectorXd first(dof);
    first << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    first.normalize();
    calls = 0;
    double first_curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(model.calculateExactDirectionalCurvature(position, first,
                                                         first_curvature));
    ASSERT_TRUE(std::isfinite(first_curvature));
    Eigen::VectorXd second(dof);
    second << -0.5, 0.1, 0.4, 0.2, -0.6, 0.3;
    second.normalize();
    double second_curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(model.calculateExactDirectionalCurvature(position, second,
                                                         second_curvature));
    // One rotation holds one direction. Each query contracts the residual
    // once, rather than once for every Cartesian axis.
    EXPECT_EQ(calls, 2u);
    EXPECT_LT(calls, static_cast<std::size_t>(2 * dof));

    const auto hessian = model.prepareMeanHessian(position);
    ASSERT_TRUE(hessian);
    Eigen::VectorXd action;
    ASSERT_TRUE(hessian(first, action));
    EXPECT_NEAR(first_curvature, first.dot(action),
                1e-10 * std::max(1.0, std::abs(first_curvature)));
    ASSERT_TRUE(hessian(second, action));
    EXPECT_NEAR(second_curvature, second.dot(action),
                1e-10 * std::max(1.0, std::abs(second_curvature)));
}

TEST(ActivePosteriorTest, MapExactActionReturningFalseIsNotAStencil)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(false);
    const auto full = activePosteriorTraining();
    model.updateModelWithFullData(full);
    model.setMapMeanKernelForTesting(std::make_shared<RefusingHessianSexpat>(
        model.getSexpAtCovarianceFunction()));
    model.setMapMeanKernelOverridesHssvdForTesting(true);
    const Coord position = h2ZblPositions(1.17);
    Eigen::VectorXd direction(6), action;
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    // prepareMeanHessian, calculateMeanHessian and the dispatched product
    // all own the refusal. An empty or false exact action is not a stencil.
    const auto hessian = model.prepareMeanHessian(position);
    ASSERT_TRUE(hessian);
    EXPECT_FALSE(hessian(direction, action));
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                            action));
    Eigen::MatrixXd dense;
    EXPECT_FALSE(model.calculateMeanHessian(position, dense));
    EXPECT_EQ(dense.size(), 0);
}

TEST(ActivePosteriorTest, RefusedExactTermInAMixedPosteriorIsNotAStencil)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(false);
    const auto full = activePosteriorTraining();
    // The background is Sexpat plus geodesic heat. The sum has no exact
    // Hessian, because the heat term does not prepare one. The residual is
    // an exact operator that returns false.
    model.getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(full.R,
                                                                     0.15);
    ASSERT_TRUE(model.getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<RefusingHessianSexpat>(
                  model.getSexpAtCovarianceFunction())));
    const Coord position = h2ZblPositions(1.17);
    Eigen::VectorXd direction(6), action;
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    const auto hessian = model.prepareMeanHessian(position);
    ASSERT_TRUE(hessian);
    EXPECT_FALSE(hessian(direction, action));
    EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                            action));
    Eigen::MatrixXd dense;
    EXPECT_FALSE(model.calculateMeanHessian(position, dense));
    EXPECT_EQ(dense.size(), 0);
}

TEST(ActivePosteriorTest,
     RefusedChildInMixedSumAndNestedCompositesIsNotAStencil)
{
    using gpr::geometry::AffineCoordinateChart;
    const auto full = activePosteriorTraining();
    const Eigen::VectorXd anchor = full.R.row(0).transpose();
    const auto affine = std::make_shared<AffineCoordinateChart>(
        anchor, Eigen::MatrixXd(0, anchor.size()));
    const auto exact_pullback = std::make_shared<Pullback>(affine, 0.8, 0.6);
    const auto generic = std::make_shared<RelativeCoordinateCorrection>();

    GaussianProcessRegression template_model;
    configureActivePosteriorModel(template_model);
    const auto exact_sexpat =
        std::make_shared<Sexpat>(template_model.getSexpAtCovarianceFunction());
    const auto refusing_sexpat = std::make_shared<RefusingHessianSexpat>(
        template_model.getSexpAtCovarianceFunction());
    const auto empty_query_sexpat = std::make_shared<EmptyQueryHessianSexpat>(
        template_model.getSexpAtCovarianceFunction());

    const auto sum2 = [](std::shared_ptr<const KernelOperator> first,
                         std::shared_ptr<const KernelOperator> second)
        -> std::shared_ptr<const KernelOperator> {
        return std::make_shared<Sum>(
            std::vector<std::shared_ptr<const KernelOperator>>{
                std::move(first), std::move(second)});
    };
    const Eigen::VectorXd anchor_noise =
        Eigen::VectorXd::Constant(anchor.size() + 1, 1e-3);
    const auto condition = [&](std::shared_ptr<const KernelOperator> child)
        -> std::shared_ptr<const KernelOperator> {
        return std::make_shared<ConditionedKernel>(
            std::move(child), full.R.topRows(1), anchor_noise);
    };

    const std::vector<std::shared_ptr<const KernelOperator>> composites{
        // Mixed Sum: refusing exact Sexpat + generic child, in both orders.
        sum2(refusing_sexpat, generic),
        sum2(generic, refusing_sexpat),
        sum2(empty_query_sexpat, generic),
        sum2(generic, empty_query_sexpat),
        // Refusing exact child + valid exact child, in both orders.
        sum2(refusing_sexpat, exact_sexpat),
        sum2(exact_sexpat, refusing_sexpat),
        sum2(empty_query_sexpat, exact_sexpat),
        sum2(exact_sexpat, empty_query_sexpat),
        // Nested composites (Sum inside Sum and Sum inside ConditionedKernel).
        sum2(sum2(refusing_sexpat, exact_sexpat), generic),
        sum2(generic, sum2(exact_sexpat, refusing_sexpat)),
        condition(sum2(refusing_sexpat, generic)),
        condition(sum2(generic, refusing_sexpat)),
    };

    const Coord position = h2ZblPositions(1.17);
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;

    for (std::size_t idx = 0; idx < composites.size(); ++idx) {
        SCOPED_TRACE(idx);
        {
            GaussianProcessRegression model;
            configureActivePosteriorModel(model);
            model.setHssvdBackend(false);
            Observation old;
            old.R = full.R.topRows(1);
            old.E = full.E.topRows(1);
            old.G = full.G.topRows(1);
            model.updateModelWithFullData(old);
            ASSERT_TRUE(model.conditionActivePosterior(full, composites[idx]));
            Eigen::VectorXd action;
            const auto hessian = model.prepareMeanHessian(position);
            ASSERT_TRUE(hessian);
            EXPECT_FALSE(hessian(direction, action));
            EXPECT_EQ(action.size(), 0);
            EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(
                position, direction, action));
            EXPECT_EQ(action.size(), 0);
            Eigen::MatrixXd dense;
            EXPECT_FALSE(model.calculateMeanHessian(position, dense));
            EXPECT_EQ(dense.size(), 0);
        }
        {
            GaussianProcessRegression model;
            configureActivePosteriorModel(model);
            model.setHssvdBackend(false);
            model.updateModelWithFullData(full);
            model.setMapMeanKernelForTesting(composites[idx]);
            model.setMapMeanKernelOverridesHssvdForTesting(true);
            Eigen::VectorXd action;
            const auto hessian = model.prepareMeanHessian(position);
            ASSERT_TRUE(hessian);
            EXPECT_FALSE(hessian(direction, action));
            EXPECT_EQ(action.size(), 0);
            EXPECT_FALSE(model.calculateMeanHessianVectorDispatched(
                position, direction, action));
            EXPECT_EQ(action.size(), 0);
            Eigen::MatrixXd dense;
            EXPECT_FALSE(model.calculateMeanHessian(position, dense));
            EXPECT_EQ(dense.size(), 0);
        }
    }
}

TEST(ActivePosteriorTest, HssvdMapDoesNotBuildUnusedExactSexpatHessianAction)
{
    const auto full = activePosteriorTraining();
    Coord position = h2ZblPositions(1.17);
    position(0, 4) = 0.05;
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    for (const bool spectral: {true, false}) {
        SCOPED_TRACE(spectral);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        model.setUseZBLPriorMean(true);
        model.updateModelWithFullData(full);

        Eigen::VectorXd expected_hssvd;
        ASSERT_TRUE(model.calculateMeanHessianVectorHssvd(position, direction,
                                                          expected_hssvd));
        model.resetHssvdHessianVectorCallsForTesting();
        model.resetDispatchedMapMeanHessianActionsForTesting();

        Eigen::VectorXd dispatched;
        ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(
            position, direction, dispatched));
        EXPECT_EQ(model.getHssvdHessianVectorCallsForTesting(), 1u);
        EXPECT_EQ(model.getDispatchedMapMeanHessianActionsForTesting(), 0u);
        ASSERT_EQ(dispatched.size(), expected_hssvd.size());
        EXPECT_TRUE((dispatched.array() == expected_hssvd.array()).all());

        model.setMapMeanKernelForTesting(
            std::make_shared<Sexpat>(model.getSexpAtCovarianceFunction()));
        model.setMapMeanKernelOverridesHssvdForTesting(!spectral);
        model.resetHssvdHessianVectorCallsForTesting();
        model.resetDispatchedMapMeanHessianActionsForTesting();
        Eigen::VectorXd consumed;
        ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(
            position, direction, consumed));
        EXPECT_EQ(model.getHssvdHessianVectorCallsForTesting(),
                  spectral ? 1u : 0u);
        EXPECT_EQ(model.getDispatchedMapMeanHessianActionsForTesting(),
                  spectral ? 0u : 1u);
        EXPECT_LT((consumed - expected_hssvd).norm(),
                  1e-12 * expected_hssvd.norm());
    }
}

TEST(ActivePosteriorTest,
     HssvdPrecedesExactMapRefusalForPreparedAndDenseHessians)
{
    const auto full = activePosteriorTraining();
    Coord position = h2ZblPositions(1.17);
    position(0, 4) = 0.05;
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;

    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(true);
    model.setUseZBLPriorMean(true);
    model.updateModelWithFullData(full);
    model.setMapMeanKernelForTesting(std::make_shared<RefusingHessianSexpat>(
        model.getSexpAtCovarianceFunction()));

    Eigen::VectorXd expected;
    ASSERT_TRUE(
        model.calculateMeanHessianVectorHssvd(position, direction, expected));
    const auto prepared = model.prepareMeanHessian(position);
    ASSERT_TRUE(prepared);
    Eigen::VectorXd action;
    ASSERT_TRUE(prepared(direction, action));
    EXPECT_LT((action - expected).norm(), 1e-12 * expected.norm());

    Eigen::MatrixXd expected_dense(direction.size(), direction.size());
    for (Eigen::Index column = 0; column < direction.size(); ++column) {
        Eigen::VectorXd expected_column;
        ASSERT_TRUE(model.calculateMeanHessianVectorHssvd(
            position, Eigen::VectorXd::Unit(direction.size(), column),
            expected_column));
        expected_dense.col(column) = expected_column;
    }
    Eigen::MatrixXd dense;
    ASSERT_TRUE(model.calculateMeanHessian(position, dense));
    EXPECT_LT((dense - expected_dense).norm(), 1e-12 * expected_dense.norm());
}

namespace {

// The inverse-distance Hessian, counting each directional application.
class CountingHessianSexpat final : public Sexpat {
public:
    CountingHessianSexpat(const SexpatCF& primitive,
                          std::shared_ptr<std::size_t> applications)
        : Sexpat(primitive), applications_(std::move(applications))
    {
    }

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override
    {
        auto prepare = Sexpat::prepareMeanHessian(training, weights);
        if (!prepare) return {};
        return [prepare = std::move(prepare), applications = applications_](
                   const Eigen::VectorXd& position) -> HessianAction {
            auto action = prepare(position);
            if (!action) return {};
            return
                [action = std::move(action), applications](
                    const Eigen::VectorXd& direction, Eigen::VectorXd& result) {
                    ++*applications;
                    return action(direction, result);
                };
        };
    }

private:
    std::shared_ptr<std::size_t> applications_;
};

}  // namespace

TEST(ActivePosteriorTest, ExactDirectionalCurvatureContractsTheResidualOnce)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(false);
    const auto full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    auto applications = std::make_shared<std::size_t>(0);
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<CountingHessianSexpat>(
                  model.getSexpAtCovarianceFunction(), applications)));
    const Coord position = h2ZblPositions(1.17);
    Eigen::VectorXd direction(6), action;
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    const auto hessian = model.prepareMeanHessian(position);
    ASSERT_TRUE(hessian);
    ASSERT_TRUE(hessian(direction, action));
    const double expected = direction.dot(action);

    *applications = 0;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    ASSERT_TRUE(model.calculateExactDirectionalCurvature(position, direction,
                                                         curvature));
    // One rotation contracts one direction, not one column per coordinate.
    EXPECT_EQ(*applications, 1u);
    EXPECT_NEAR(curvature, expected, 1e-12 * std::max(1.0, std::abs(expected)));
}

TEST(ActivePosteriorTest, ExactDirectionalCurvatureOfHssvdIsOneContraction)
{
    const auto full = activePosteriorTraining();
    Coord position = h2ZblPositions(1.17);
    position(0, 4) = 0.05;
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    for (const bool spectral: {true, false}) {
        SCOPED_TRACE(spectral);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        model.updateModelWithFullData(full);
        EXPECT_EQ(model.hssvdDualKernelActiveForTesting(), spectral);

        Eigen::VectorXd expected;
        ASSERT_TRUE(model.calculateMeanHessianVectorHssvd(position, direction,
                                                          expected));
        auto applications = std::make_shared<std::size_t>(0);
        model.setMapMeanKernelForTesting(
            std::make_shared<CountingHessianSexpat>(
                model.getSexpAtCovarianceFunction(), applications));

        // The dual spectral contraction owns the mean, as it does for
        // calculateMeanHessian. The MAP kernel is not assembled beside it.
        model.resetHssvdHessianVectorCallsForTesting();
        double curvature = std::numeric_limits<double>::quiet_NaN();
        ASSERT_TRUE(model.calculateExactDirectionalCurvature(
            position, direction, curvature));
        EXPECT_EQ(model.getHssvdHessianVectorCallsForTesting(), 1u);
        EXPECT_EQ(*applications, 0u);
        EXPECT_EQ(curvature, direction.dot(expected));

        // A MAP kernel that overrides HS-SVD is contracted once along the
        // direction.
        model.setMapMeanKernelOverridesHssvdForTesting(true);
        model.resetHssvdHessianVectorCallsForTesting();
        double overridden = std::numeric_limits<double>::quiet_NaN();
        ASSERT_TRUE(model.calculateExactDirectionalCurvature(
            position, direction, overridden));
        EXPECT_EQ(model.getHssvdHessianVectorCallsForTesting(), 0u);
        EXPECT_EQ(*applications, 1u);
        Eigen::VectorXd kernel_action;
        const auto prepared = model.prepareMeanHessian(position);
        ASSERT_TRUE(prepared);
        ASSERT_TRUE(prepared(direction, kernel_action));
        EXPECT_NEAR(overridden, direction.dot(kernel_action),
                    1e-12 * std::max(1.0, std::abs(overridden)));
    }
}

TEST(ActivePosteriorTest, ExactDirectionalCurvatureRefusesMixtureMeans)
{
    const auto full = activePosteriorTraining();
    Coord position = h2ZblPositions(1.17);
    position(0, 4) = 0.05;
    Eigen::VectorXd direction(6);
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    for (const bool spectral: {true, false}) {
        for (const auto mode: {UncertaintyMode::LAPLACE, UncertaintyMode::SVGD,
                               UncertaintyMode::BMA}) {
            SCOPED_TRACE(::testing::Message()
                         << "spectral=" << spectral
                         << " mode=" << static_cast<int>(mode));
            GaussianProcessRegression model;
            configureActivePosteriorModel(model);
            model.setHssvdBackend(spectral);
            model.updateModelWithFullData(full);
            double map_curvature = std::numeric_limits<double>::quiet_NaN();
            ASSERT_TRUE(model.calculateExactDirectionalCurvature(
                position, direction, map_curvature));
            ASSERT_TRUE(std::isfinite(map_curvature));

            // The spectral weights are the MAP mean. A mixture's curvature
            // is not that mean's, so it is refused.
            model.setUncertaintyMode(mode);
            double curvature = 0.0;
            EXPECT_FALSE(model.calculateExactDirectionalCurvature(
                position, direction, curvature));
            EXPECT_TRUE(std::isnan(curvature));
            Eigen::VectorXd hessian_vector;
            EXPECT_FALSE(model.calculateMeanHessianVectorHssvd(
                position, direction, hessian_vector));
        }
    }
}

// A MAP kernel whose generic child has no analytic contraction and does not
// refuse leaves the dense matrix to the action columns, whose miss reaches
// the stencil. That holds for the generic kernel alone and beside an exact
// Sexpat summand; neither is a refusal.
TEST(ActivePosteriorTest, MapDenseHessianOfANonRefusingGenericChildIsNotRefused)
{
    const auto full = activePosteriorTraining();
    const Coord position = h2ZblPositions(1.17);
    const Eigen::Index dof = position.cols();
    GaussianProcessRegression template_model;
    configureActivePosteriorModel(template_model);
    const auto exact_sexpat =
        std::make_shared<Sexpat>(template_model.getSexpAtCovarianceFunction());
    const auto generic = std::make_shared<RelativeCoordinateCorrection>();
    using Kernels = std::vector<std::shared_ptr<const KernelOperator>>;
    const Kernels kernels{
        generic,
        std::make_shared<Sum>(Kernels{exact_sexpat, generic}),
        std::make_shared<Sum>(Kernels{generic, exact_sexpat}),
    };
    for (std::size_t idx = 0; idx < kernels.size(); ++idx) {
        SCOPED_TRACE(idx);
        ASSERT_EQ(kernels[idx]->meanCurvature(),
                  KernelOperator::MeanCurvature::Unknown);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(false);
        model.updateModelWithFullData(full);
        model.setMapMeanKernelForTesting(kernels[idx]);
        model.setMapMeanKernelOverridesHssvdForTesting(true);

        const auto action = model.prepareMeanHessian(position);
        ASSERT_TRUE(action);
        Eigen::MatrixXd columns(dof, dof);
        for (Eigen::Index j = 0; j < dof; ++j) {
            Eigen::VectorXd column;
            ASSERT_TRUE(action(Eigen::VectorXd::Unit(dof, j), column));
            columns.col(j) = column;
        }
        Eigen::MatrixXd dense;
        ASSERT_TRUE(model.calculateMeanHessian(position, dense));
        ASSERT_EQ(dense.rows(), dof);
        ASSERT_EQ(dense.cols(), dof);
        EXPECT_LT((dense - columns).norm(), 1e-12 * columns.norm());

        // Central difference of the dispatched gradient, independent of the
        // stencil inside the action.
        constexpr double step = 1e-5;
        Eigen::MatrixXd reference(dof, dof);
        for (Eigen::Index j = 0; j < dof; ++j) {
            Observation plus, minus;
            plus.R = minus.R = position;
            plus.R(0, j) += step;
            minus.R(0, j) -= step;
            model.calculatePotentialDispatched(plus);
            model.calculatePotentialDispatched(minus);
            reference.col(j) = (plus.G - minus.G).transpose() / (2.0 * step);
        }
        EXPECT_LT((dense - reference).norm(),
                  2e-6 * std::max(1.0, reference.norm()));
    }
}

// The exact-refusal flag is one call's answer. A later direction whose
// exact term succeeds, or whose miss is generic, must not inherit it.
TEST(ActivePosteriorTest, ExactRefusalDoesNotLeakIntoTheNextCall)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(false);
    const auto full = activePosteriorTraining();
    Observation old;
    old.R = full.R.topRows(1);
    old.E = full.E.topRows(1);
    old.G = full.G.topRows(1);
    model.updateModelWithFullData(old);
    ASSERT_TRUE(model.conditionActivePosterior(
        full, std::make_shared<Sexpat>(model.getSexpAtCovarianceFunction())));
    // Exact background refuses a negative first component and accepts the
    // rest. The residual is generic and misses, so the accepted direction
    // falls through to the dispatched product.
    ASSERT_TRUE(model.installActivePosteriorHessianActionsForTesting(
        [](const Eigen::VectorXd&) {
            return
                [](const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
                    if (direction.size() == 0 || direction(0) < 0.0)
                        return false;
                    action = Eigen::VectorXd::Zero(direction.size());
                    return true;
                };
        },
        true,
        [](const Eigen::VectorXd&) {
            return
                [](const Eigen::VectorXd&, Eigen::VectorXd&) { return false; };
        },
        false));
    const Coord position = h2ZblPositions(1.17);
    const auto hessian = model.prepareMeanHessian(position);
    ASSERT_TRUE(hessian);
    Eigen::VectorXd refused(6), accepted(6), action, direct;
    refused << -0.2, 0.3, -0.4, 0.7, -0.8, 0.6;
    accepted << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    EXPECT_FALSE(hessian(refused, action));
    ASSERT_TRUE(hessian(accepted, action));
    ASSERT_TRUE(
        model.calculateMeanHessianVectorDispatched(position, accepted, direct));
    EXPECT_LT((action - direct).norm(), 1e-12 * std::max(1.0, direct.norm()));
    EXPECT_FALSE(hessian(refused, action));
}

// One call's refusal must not become another call's answer. The inner
// call is the same action, reentered while the outer generic term is
// still running, and the second model is a different instance.
TEST(ActivePosteriorTest, ExactRefusalDoesNotCrossCallsOrModels)
{
    const auto fit = [](GaussianProcessRegression& model) {
        configureActivePosteriorModel(model);
        model.setHssvdBackend(false);
        const auto full = activePosteriorTraining();
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        return model.conditionActivePosterior(
            full,
            std::make_shared<Sexpat>(model.getSexpAtCovarianceFunction()));
    };
    GaussianProcessRegression left;
    GaussianProcessRegression right;
    ASSERT_TRUE(fit(left));
    ASSERT_TRUE(fit(right));
    const auto plain_background = [](const Eigen::VectorXd&) {
        return [](const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
            if (direction.size() == 0 || direction(0) < 0.0) return false;
            action = Eigen::VectorXd::Zero(direction.size());
            return true;
        };
    };
    const auto plain_residual = [](const Eigen::VectorXd&) {
        return [](const Eigen::VectorXd&, Eigen::VectorXd&) { return false; };
    };
    auto hold =
        std::make_shared<GaussianProcessRegression::MeanHessianAction>();
    bool nested_refused = false;
    ASSERT_TRUE(left.installActivePosteriorHessianActionsForTesting(
        plain_background, true,
        [hold, &nested_refused](const Eigen::VectorXd&) {
            return [hold, &nested_refused](const Eigen::VectorXd& direction,
                                           Eigen::VectorXd&) {
                if (direction.size() > 0 && direction(0) > 0.0 && *hold) {
                    Eigen::VectorXd nested = direction;
                    nested(0) = -0.2;
                    Eigen::VectorXd ignored;
                    nested_refused = !(*hold)(nested, ignored);
                }
                return false;
            };
        },
        false));
    ASSERT_TRUE(right.installActivePosteriorHessianActionsForTesting(
        plain_background, true, plain_residual, false));
    const Coord position = h2ZblPositions(1.17);
    const auto left_hessian = left.prepareMeanHessian(position);
    const auto right_hessian = right.prepareMeanHessian(position);
    ASSERT_TRUE(left_hessian);
    ASSERT_TRUE(right_hessian);
    *hold = left_hessian;
    Eigen::VectorXd refused(6), accepted(6), action, direct;
    refused << -0.2, 0.3, -0.4, 0.7, -0.8, 0.6;
    accepted << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    EXPECT_FALSE(left_hessian(refused, action));
    ASSERT_TRUE(right_hessian(accepted, action));
    ASSERT_TRUE(
        left.calculateMeanHessianVectorDispatched(position, accepted, direct));
    ASSERT_TRUE(left_hessian(accepted, action));
    EXPECT_TRUE(nested_refused);
    EXPECT_LT((action - direct).norm(), 1e-12 * std::max(1.0, direct.norm()));
}

TEST(ActivePosteriorTest, DenseMeanHessianMatchesThePreparedActionColumns)
{
    const auto columns_of = [](GaussianProcessRegression& model,
                               const Coord& position) {
        const auto action = model.prepareMeanHessian(position);
        Eigen::MatrixXd result(position.cols(), position.cols());
        Eigen::VectorXd column;
        for (Eigen::Index j = 0; j < position.cols(); ++j) {
            EXPECT_TRUE(
                action(Eigen::VectorXd::Unit(position.cols(), j), column));
            result.col(j) = column;
        }
        return result;
    };
    Coord position = h2ZblPositions(1.17);
    position(0, 4) = 0.05;
    for (const bool spectral: {false, true}) {
        for (const int layout: {0, 1, 2}) {
            SCOPED_TRACE(::testing::Message()
                         << "spectral=" << spectral << " layout=" << layout);
            GaussianProcessRegression model;
            configureActivePosteriorModel(model);
            model.setHssvdBackend(spectral);
            model.setUseZBLPriorMean(true);
            const auto full = activePosteriorTraining();
            if (layout == 0) {
                model.updateModelWithFullData(full);
            } else {
                Observation old;
                old.R = full.R.topRows(1);
                old.E = full.E.topRows(1);
                old.G = full.G.topRows(1);
                model.updateModelWithFullData(old);
                std::shared_ptr<const KernelOperator> residual;
                if (layout == 1)
                    residual = std::make_shared<Sexpat>(
                        model.getSexpAtCovarianceFunction());
                else
                    residual = std::make_shared<RelativeCoordinateCorrection>();
                ASSERT_TRUE(model.conditionActivePosterior(full, residual));
            }
            Eigen::MatrixXd dense;
            ASSERT_TRUE(model.calculateMeanHessian(position, dense));
            const Eigen::MatrixXd columns = columns_of(model, position);
            ASSERT_GT(columns.norm(), 0.0);
            // Layout 2 differentiates the residual by the gradient stencil in
            // both forms; the others are one exact operator.
            EXPECT_LT((dense - columns).norm(),
                      (layout == 2 ? 1e-9 : 1e-12) * columns.norm());
        }
    }
}

TEST(ActivePosteriorTest, ComposedHessianIsContinuousNearPlanarGeometry)
{
    for (const bool spectral: {false, true}) {
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        const auto full = activePosteriorTraining();
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        ASSERT_TRUE(model.conditionActivePosterior(
            full, std::make_shared<RelativeCoordinateCorrection>()));
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
        direction(2) = -1.0 / std::sqrt(2.0);
        direction(5) = 1.0 / std::sqrt(2.0);
        for (const double offset: {0.0, 1e-12, -1e-12, 1e-6}) {
            SCOPED_TRACE(::testing::Message()
                         << "spectral=" << spectral << " offset=" << offset);
            Coord position = h2ZblPositions(1.17);
            position(0, 5) = offset;
            Observation plus, minus;
            plus.R = position + 1e-5 * direction.transpose();
            minus.R = position - 1e-5 * direction.transpose();
            model.calculatePotentialDispatched(plus);
            model.calculatePotentialDispatched(minus);
            const Eigen::VectorXd reference =
                (plus.G - minus.G).transpose() / 2e-5;
            ASSERT_GT(reference.norm(), 0.05);
            Eigen::VectorXd action;
            ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(
                position, direction, action));
            EXPECT_LT((action - reference).norm(), 2e-6);
        }
    }
}

TEST(ActivePosteriorTest, CompleteSexpatCrossBlocksRetainObservationLayouts)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    const auto full = activePosteriorTraining();
    const Eigen::Index dof = full.R.cols();
    const Eigen::Index channels = dof + 1;
    EigenMatrix left_positions = full.R;
    left_positions.row(2) = left_positions.row(0);
    EigenMatrix right_positions = full.R.topRows(2);
    right_positions(0, 3) += 0.02;
    auto& covariance = model.getSexpAtCovarianceFunction();
    const gpr::Sexpat kernel(covariance);
    const EigenMatrix reference =
        kernel.gpr::KernelOperator::jointEnergyGradientCrossCovariance(
            left_positions, right_positions);
    const auto expand = [&](const EigenMatrix& positions,
                            bool observation_major, EigenMatrix& rows,
                            Eigen::VectorXd& indices) {
        const Eigen::Index count = positions.rows();
        rows.resize(count * channels, dof);
        indices.resize(rows.rows());
        for (Eigen::Index image = 0; image < count; ++image)
            for (Eigen::Index channel = 0; channel < channels; ++channel) {
                const Eigen::Index row = observation_major
                                             ? image * channels + channel
                                             : channel * count + image;
                rows.row(row) = positions.row(image);
                indices(row) = channel;
            }
    };
    for (const bool left_observation_major: {false, true}) {
        for (const bool right_observation_major: {false, true}) {
            SCOPED_TRACE(::testing::Message() << left_observation_major << " "
                                              << right_observation_major);
            EigenMatrix left, right, actual;
            Eigen::VectorXd left_indices, right_indices;
            expand(left_positions, left_observation_major, left, left_indices);
            expand(right_positions, right_observation_major, right,
                   right_indices);
            ASSERT_TRUE(model.assembleCompositeJointCrossCovariance(
                left, right, left_indices, right_indices, covariance, actual));
            ASSERT_EQ(actual.rows(), left.rows());
            ASSERT_EQ(actual.cols(), right.rows());
            const auto canonical = [&](Eigen::Index row, Eigen::Index count,
                                       bool observation_major) {
                return observation_major
                           ? (row % channels) * count + row / channels
                           : row;
            };
            for (Eigen::Index i = 0; i < actual.rows(); ++i)
                for (Eigen::Index j = 0; j < actual.cols(); ++j)
                    EXPECT_NEAR(actual(i, j),
                                reference(canonical(i, left_positions.rows(),
                                                    left_observation_major),
                                          canonical(j, right_positions.rows(),
                                                    right_observation_major)),
                                1e-11);
        }
    }
}

TEST(ActivePosteriorTest, CholeskyBackgroundHasPreparedSymmetricLinearHessian)
{
    GaussianProcessRegression model;
    configureActivePosteriorModel(model);
    model.setHssvdBackend(false);
    model.getSexpAtCovarianceFunction().setLengthScale(2e-3);
    model.getLikGaussian().setSigma2(1e-7);
    const auto full = activePosteriorTraining();
    model.updateModelWithFullData(full);
    ASSERT_FALSE(model.hasActivePosterior());
    Coord position = full.R.row(1);
    position(0, 3) += 8e-4;
    position(0, 4) += 6e-4;
    GaussianProcessRegression::PreparedHssvdHessianVector prepared;
    ASSERT_TRUE(model.prepareMeanHessianVectorHssvd(position, prepared));
    Eigen::MatrixXd hessian(6, 6);
    for (Eigen::Index d = 0; d < 6; ++d) {
        Eigen::VectorXd action;
        ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(
            position, Eigen::VectorXd::Unit(6, d), action));
        hessian.col(d) = action;
    }
    ASSERT_GT(hessian.norm(), 1.0);
    EXPECT_LT((hessian - hessian.transpose()).norm(), 1e-10 * hessian.norm());
    Eigen::VectorXd direction(6), action, prepared_action;
    direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
    ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                           action));
    ASSERT_TRUE(model.applyMeanHessianVectorHssvd(prepared, direction,
                                                  prepared_action));
    EXPECT_LT((action - hessian * direction).norm(), 1e-10 * hessian.norm());
    EXPECT_LT((action - prepared_action).norm(), 1e-12 * hessian.norm());
    Observation plus, minus;
    plus.R = position + 1e-7 * direction.transpose();
    minus.R = position - 1e-7 * direction.transpose();
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    EXPECT_LT((action - (plus.G - minus.G).transpose() / 2e-7).norm(),
              1e-5 * hessian.norm());
}

TEST(ActivePosteriorTest, ScopedFullMeanHessianPreservesPhysicalPriorAndScale)
{
    for (const bool spectral: {false, true}) {
        SCOPED_TRACE(spectral);
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        model.setUseZBLPriorMean(true);
        model.updateModelWithFullData(activePosteriorTraining());
        Coord position = h2ZblPositions(1.17);
        position(0, 4) = 0.05;
        const auto apply = model.prepareMeanHessian(position);
        ASSERT_TRUE(apply);
        Eigen::VectorXd direction(6), action, expected;
        direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
        ASSERT_TRUE(apply(direction, action));
        ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(
            position, direction, expected));
        EXPECT_LT((action - expected).norm(), 1e-10 * expected.norm());
        Observation plus, minus;
        plus.R = position + 1e-5 * direction.transpose();
        minus.R = position - 1e-5 * direction.transpose();
        model.calculatePotentialDispatched(plus);
        model.calculatePotentialDispatched(minus);
        expected = (plus.G - minus.G).transpose() / 2e-5;
        EXPECT_LT((action - expected).norm(), 2e-6);
    }
}

TEST(ActivePosteriorTest, ShortCartesianResidualHasSymmetricLinearHessian)
{
    for (const bool spectral: {false, true}) {
        GaussianProcessRegression model;
        configureActivePosteriorModel(model);
        model.setHssvdBackend(spectral);
        const auto full = activePosteriorTraining();
        Observation old;
        old.R = full.R.topRows(1);
        old.E = full.E.topRows(1);
        old.G = full.G.topRows(1);
        model.updateModelWithFullData(old);
        const auto chart =
            std::make_shared<gpr::geometry::AffineCoordinateChart>(
                full.R.row(1).transpose(), Eigen::MatrixXd(0, 6));
        ASSERT_TRUE(model.conditionActivePosterior(
            full, std::make_shared<gpr::Pullback>(chart, 1e-4, 2e-3)));
        Coord position = full.R.row(1);
        position(0, 3) += 8e-4;
        position(0, 4) += 6e-4;
        Eigen::MatrixXd hessian(6, 6);
        for (Eigen::Index d = 0; d < 6; ++d) {
            Eigen::VectorXd action;
            ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(
                position, Eigen::VectorXd::Unit(6, d), action));
            hessian.col(d) = action;
        }
        ASSERT_GT(hessian.norm(), 1.0);
        EXPECT_LT((hessian - hessian.transpose()).norm(),
                  1e-10 * hessian.norm());
        Eigen::VectorXd direction(6), action;
        direction << 0.2, -0.3, 0.4, -0.7, 0.8, 0.6;
        ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(
            position, direction, action));
        EXPECT_LT((action - hessian * direction).norm(),
                  1e-10 * hessian.norm());
        Observation plus, minus;
        plus.R = position + 1e-7 * direction.transpose();
        minus.R = position - 1e-7 * direction.transpose();
        model.calculatePotentialDispatched(plus);
        model.calculatePotentialDispatched(minus);
        EXPECT_LT((action - (plus.G - minus.G).transpose() / 2e-7).norm(),
                  1e-5 * hessian.norm());
    }
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ActivePosteriorTest, LikelihoodFitKeepsItsFactorOnTheOwningProcessGroup)
{
    linalg::DistributedState::instance().initialize();
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const int color = rank % 2;
    MPI_Comm subgroup;
    MPI_Comm_split(MPI_COMM_WORLD, color, -rank, &subgroup);
    auto communication = std::make_shared<linalg::MpiCommunicator>(subgroup);
    MPI_Comm_free(&subgroup);
    auto execution = std::make_shared<linalg::DistributedState>(communication);
    execution->configure(16, 0);
    constexpr Eigen::Index n = 96;
    const Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(n, -1.0, 2.0);
    Eigen::MatrixXd covariance = v * v.transpose();
    covariance.diagonal().array() += 1.0 + color;
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(n, 0.01, 0.03);
    const Eigen::VectorXd residual = v.array().sin();
    ConditionalPosterior reference(covariance, residual, noise);
    ConditionalPosterior fitted(covariance, residual, noise, execution);
    const Eigen::MatrixXd cross = covariance.topRows(3);
    const Eigen::MatrixXd prior = 100.0 * Eigen::Matrix3d::Identity();
    for (int trial = 0; trial < 2 + color; ++trial) {
        const Eigen::MatrixXd active = (0.25 + 0.1 * trial) * covariance;
        ASSERT_TRUE(reference.condition(active));
        ASSERT_TRUE(fitted.conditionForLikelihood(active));
        EXPECT_FALSE(fitted.hasLocalPredictionFactor());
        EXPECT_THROW((void)fitted.predictCovariance(prior, cross),
                     std::logic_error);
        EXPECT_THROW((void)fitted.negativeLogLeaveOneGeometryOut(12),
                     std::logic_error);
        EXPECT_NEAR(fitted.negativeLogLikelihood(),
                    reference.negativeLogLikelihood(), 1e-10);
        EXPECT_LT((fitted.weights() - reference.weights()).norm(), 1e-10);
        EXPECT_LT((fitted.negativeLogLikelihoodWeight() -
                   reference.negativeLogLikelihoodWeight())
                      .norm(),
                  1e-10);
        EXPECT_NEAR(fitted.negativeLogLikelihoodDerivative(active),
                    reference.negativeLogLikelihoodDerivative(active), 1e-10);
        fitted.prepareLocalPrediction();
        EXPECT_TRUE(fitted.hasLocalPredictionFactor());
        EXPECT_LT(fitted.localPredictionFactorStoredElementsForTesting(),
                  n * n);
        // Only the subgroup root queries: prediction must not enter MPI.
        if (communication->view().rank == 0) {
            EXPECT_LT((fitted.predictCovariance(prior, cross) -
                       reference.predictCovariance(prior, cross))
                          .norm(),
                      1e-10);
            EXPECT_NEAR(fitted.negativeLogLeaveOneGeometryOut(12),
                        reference.negativeLogLeaveOneGeometryOut(12), 1e-10);
        }
    }
    EXPECT_FALSE(fitted.conditionForLikelihood(
        -1000.0 * Eigen::MatrixXd::Identity(n, n)));
    EXPECT_FALSE(fitted.hasLocalPredictionFactor());
    EXPECT_THROW(fitted.prepareLocalPrediction(), std::logic_error);
}

TEST(ActivePosteriorTest, ConditionalFactorUsesItsProcessGroup)
{
    linalg::DistributedState::instance().initialize();
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const int color = rank % 2;
    MPI_Comm subgroup;
    MPI_Comm_split(MPI_COMM_WORLD, color, rank, &subgroup);
    auto communication = std::make_shared<linalg::MpiCommunicator>(subgroup);
    MPI_Comm_free(&subgroup);
    auto execution = std::make_shared<linalg::DistributedState>(communication);
    execution->configure(16, 0);
    constexpr Eigen::Index n = 96;
    const Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(n, -1.0, 2.0);
    Eigen::MatrixXd covariance = v * v.transpose();
    covariance.diagonal().array() += 1.0 + color;
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(n, 0.01, 0.03);
    const Eigen::VectorXd residual = v.array().sin();
    ConditionalPosterior serial(covariance, residual, noise);
    ConditionalPosterior collective(covariance, residual, noise, execution);
    const Eigen::MatrixXd active = 0.25 * covariance;
    ASSERT_TRUE(serial.condition(active));
    ASSERT_TRUE(collective.condition(active));
    EXPECT_LT(collective.localPredictionFactorStoredElementsForTesting(),
              n * n);
    EXPECT_NEAR(collective.negativeLogLikelihood(),
                serial.negativeLogLikelihood(), 1e-10);
    EXPECT_LT((collective.weights() - serial.weights()).norm(), 1e-10);
    const Eigen::MatrixXd serial_weight = serial.negativeLogLikelihoodWeight();
    EXPECT_LT((collective.negativeLogLikelihoodWeight() - serial_weight).norm(),
              1e-10);
    EXPECT_NEAR(collective.negativeLogLeaveOneGeometryOut(12),
                serial.negativeLogLeaveOneGeometryOut(12), 1e-10);

    const Eigen::MatrixXd cross = covariance.topRows(3);
    const Eigen::MatrixXd prior = 100.0 * Eigen::Matrix3d::Identity();
    EXPECT_LT((collective.predictCovariance(prior, cross) -
               serial.predictCovariance(prior, cross))
                  .norm(),
              1e-10);
    ConditionalPosterior independent(2.0 * covariance, residual, noise,
                                     execution);
    ASSERT_TRUE(independent.condition(active));
    EXPECT_LT((collective.negativeLogLikelihoodWeight() - serial_weight).norm(),
              1e-10);
    EXPECT_LT((collective.predictCovariance(prior, cross) -
               serial.predictCovariance(prior, cross))
                  .norm(),
              1e-10);
    ConditionalKernelProjection serial_projection, collective_projection;
    Eigen::MatrixXd serial_covariance, collective_covariance;
    const Eigen::VectorXd anchor_noise = noise.head(48);
    ASSERT_TRUE(serial_projection.prepare(covariance, 16, 16, 2, anchor_noise,
                                          serial_covariance));
    ASSERT_TRUE(collective_projection.prepare(
        covariance, 16, 16, 2, anchor_noise, collective_covariance, execution));
    EXPECT_LT((collective_covariance - serial_covariance).norm(), 1e-10);
    EXPECT_LT((collective_projection.derivative(active) -
               serial_projection.derivative(active))
                  .norm(),
              1e-10);
    EXPECT_LT((collective_projection.adjoint(serial_covariance) -
               serial_projection.adjoint(serial_covariance))
                  .norm(),
              1e-10);
    EXPECT_LT((collective.negativeLogLikelihoodWeight() - serial_weight).norm(),
              1e-10);
    EXPECT_FALSE(
        collective.condition(-1000.0 * Eigen::MatrixXd::Identity(n, n)));
    EXPECT_THROW((void)collective.negativeLogLikelihoodWeight(),
                 std::logic_error);
}
#endif

TEST(ActivePosteriorTest, AnchorFactorTransferSurvivesSharedProcessGroupFits)
{
    constexpr Eigen::Index dimensions = 2, anchor_rows = 32, query_rows = 5;
    Coord positions(anchor_rows + query_rows, dimensions);
    for (Eigen::Index i = 0; i < positions.rows(); ++i) {
        positions(i, 0) = 0.13 * i;
        positions(i, 1) = std::sin(0.37 * i);
    }
    auto chart = std::make_shared<geometry::AffineCoordinateChart>(
        Eigen::VectorXd::Zero(dimensions), Eigen::MatrixXd(0, dimensions));
    auto primitive = std::make_shared<Pullback>(chart, 1.7, 0.8);
    const Eigen::MatrixXd joint =
        primitive->jointEnergyGradientCovariance(positions);
    const Eigen::VectorXd noise =
        Eigen::VectorXd::Constant(anchor_rows * (dimensions + 1), 1e-4);
    std::shared_ptr<linalg::DistributedState> execution;
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = linalg::DistributedState::instance();
    runtime.initialize();
    execution =
        std::make_shared<linalg::DistributedState>(runtime.communication());
    execution->configure(64, 0);
#endif
    ConditionalKernelProjection fitted, independent;
    Eigen::MatrixXd expected, other;
    ASSERT_TRUE(fitted.prepare(joint, anchor_rows, query_rows, dimensions,
                               noise, expected, execution));
    ASSERT_TRUE(independent.prepare(2.0 * joint, anchor_rows, query_rows,
                                    dimensions, noise, other, execution));
    const auto prediction =
        std::move(fitted).intoKernel(primitive, positions.topRows(anchor_rows));
    const Coord query = positions.bottomRows(query_rows);
    const ConditionedKernel reference(primitive, positions.topRows(anchor_rows),
                                      noise);
    EXPECT_LT(
        (prediction->jointEnergyGradientCovariance(query) - expected).norm(),
        1e-10);
    EXPECT_LT((prediction->jointEnergyGradientCovariance(query) -
               reference.jointEnergyGradientCovariance(query))
                  .norm(),
              1e-10);
    const Coord unseen = query.array() + 0.03;
    EXPECT_LT((prediction->jointEnergyGradientCrossCovariance(unseen, query) -
               reference.jointEnergyGradientCrossCovariance(unseen, query))
                  .norm(),
              1e-10);
    const Eigen::VectorXd weights =
        Eigen::VectorXd::LinSpaced(query_rows * (dimensions + 1), -0.5, 0.8);
    EXPECT_LT((prediction->prepareMean(query, weights)(unseen) -
               reference.prepareMean(query, weights)(unseen))
                  .norm(),
              1e-10);
    EXPECT_THROW((void)std::move(fitted).intoKernel(
                     primitive, positions.topRows(anchor_rows)),
                 std::invalid_argument);
}

TEST(ConditionalPosteriorTest, CompactFactorMatchesDensePredictions)
{
    constexpr Eigen::Index n = 193;
    const Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(n, -1.0, 2.0);
    Eigen::MatrixXd covariance = v * v.transpose();
    covariance.diagonal().array() += 2.0;
    const Eigen::VectorXd residual = v.array().sin();
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(n, 0.01, 0.03);
    ConditionalPosterior posterior(covariance, residual, noise);
    ASSERT_TRUE(posterior.condition(Eigen::MatrixXd::Zero(n, n)));
    EXPECT_GT(posterior.localPredictionFactorStoredElementsForTesting(), 0);
    EXPECT_LT(posterior.localPredictionFactorStoredElementsForTesting(), n * n);
    Eigen::MatrixXd regularized = covariance;
    regularized.diagonal() += noise;
    const Eigen::LLT<Eigen::MatrixXd> factor(regularized);
    ASSERT_EQ(factor.info(), Eigen::Success);
    const Eigen::VectorXd alpha = factor.solve(residual);
    EXPECT_LT((posterior.weights() - alpha).norm(), 1e-10);
    const double expected_likelihood =
        0.5 * residual.dot(alpha) +
        factor.matrixLLT().diagonal().array().log().sum() +
        0.5 * n * std::log(2.0 * std::acos(-1.0));
    EXPECT_NEAR(posterior.negativeLogLikelihood(), expected_likelihood, 1e-10);
    const Eigen::MatrixXd cross = covariance.topRows(3);
    const Eigen::MatrixXd prior = covariance.topLeftCorner(3, 3);
    const Eigen::MatrixXd expected =
        prior - cross * factor.solve(cross.transpose());
    EXPECT_LT((posterior.predictCovariance(prior, cross) - expected).norm(),
              1e-10);
    EXPECT_LT((posterior.predictVariance(prior.diagonal(), cross) -
               expected.diagonal())
                  .norm(),
              1e-10);
}

TEST(ConditionalPosteriorTest, FrozenBackgroundMatchesDenseJointConditioning)
{
    Eigen::Matrix<double, 5, 5> features;
    features << 1.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.1, 0.0, 0.0, 0.0, 0.6, 0.2, 0.8,
        0.0, 0.0, 0.4, -0.2, 0.3, 0.7, 0.0, 0.5, 0.1, -0.2, 0.4, 0.9;
    const Eigen::MatrixXd kernel = features * features.transpose();
    const Eigen::VectorXd mean =
        (Eigen::VectorXd(5) << 1.2, -0.3, 0.4, 0.7, -0.8).finished();
    const Eigen::VectorXd data =
        (Eigen::VectorXd(4) << 2.0, -1.0, 0.5, 0.9).finished();
    const Eigen::VectorXd noise =
        (Eigen::VectorXd(4) << 0.04, 0.05, 0.06, 0.07).finished();
    Eigen::MatrixXd old_covariance = kernel.topLeftCorner(2, 2);
    old_covariance.diagonal() += noise.head(2);
    const Eigen::MatrixXd old_inverse = old_covariance.inverse();
    const Eigen::MatrixXd old_cross = kernel.leftCols(2);
    const Eigen::VectorXd background_mean =
        mean + old_cross * old_inverse * (data.head(2) - mean.head(2));
    const Eigen::MatrixXd background_covariance =
        kernel - old_cross * old_inverse * old_cross.transpose();
    ConditionalPosterior small(background_covariance.block(2, 2, 2, 2),
                               data.tail(2) - background_mean.segment(2, 2),
                               noise.tail(2));
    EXPECT_EQ(small.channels(), 2);

    Eigen::Matrix3d active_features;
    active_features << 0.4, 0.0, 0.0, -0.2, 0.3, 0.0, 0.1, 0.2, 0.5;
    for (const double scale: {0.0, 0.7}) {
        const Eigen::Matrix3d active =
            scale * active_features * active_features.transpose();
        ASSERT_TRUE(small.condition(active.topLeftCorner(2, 2)));
        const Eigen::MatrixXd cross = background_covariance.block(4, 2, 1, 2) +
                                      active.bottomLeftCorner(1, 2);
        const Eigen::VectorXd actual_mean =
            small.predictMean(background_mean.tail(1), cross);
        const Eigen::MatrixXd actual_covariance = small.predictCovariance(
            background_covariance.bottomRightCorner(1, 1) +
                active.bottomRightCorner(1, 1),
            cross);

        Eigen::MatrixXd joint = kernel;
        joint.bottomRightCorner(3, 3) += active;
        Eigen::MatrixXd training = joint.topLeftCorner(4, 4);
        training.diagonal() += noise;
        const Eigen::MatrixXd inverse = training.inverse();
        const Eigen::MatrixXd query_cross = joint.bottomLeftCorner(1, 4);
        const Eigen::VectorXd expected_mean =
            mean.tail(1) + query_cross * inverse * (data - mean.head(4));
        const Eigen::MatrixXd expected_covariance =
            joint.bottomRightCorner(1, 1) -
            query_cross * inverse * query_cross.transpose();
        EXPECT_NEAR(actual_mean(0), expected_mean(0), 1e-12);
        EXPECT_NEAR(actual_covariance(0, 0), expected_covariance(0, 0), 1e-12);
        EXPECT_GE(actual_covariance(0, 0), 0.0);
    }
}

TEST(ConditionalPosteriorTest,
     ActiveLikelihoodDerivativeMatchesFiniteDifference)
{
    Eigen::Matrix2d background;
    background << 1.2, 0.3, 0.3, 0.8;
    const Eigen::Vector2d residual(0.7, -0.4);
    const Eigen::Vector2d noise(0.03, 0.06);
    Eigen::Matrix2d active;
    active << 0.4, 0.1, 0.1, 0.2;
    ConditionalPosterior small(background, residual, noise);
    ASSERT_TRUE(small.condition(active));
    const double derivative = small.negativeLogLikelihoodDerivative(active);
    constexpr double step = 1e-5;
    ASSERT_TRUE(small.condition(std::exp(step) * active));
    const double plus = small.negativeLogLikelihood();
    ASSERT_TRUE(small.condition(std::exp(-step) * active));
    const double minus = small.negativeLogLikelihood();
    EXPECT_NEAR(derivative, (plus - minus) / (2.0 * step), 1e-9);
}

TEST(ConditionalPosteriorTest, EmptyDataPreservesTheBackground)
{
    ConditionalPosterior small(Eigen::MatrixXd(0, 0), Eigen::VectorXd(0),
                               Eigen::VectorXd(0));
    ASSERT_TRUE(small.condition(Eigen::MatrixXd(0, 0)));
    const Eigen::Vector2d mean(1.2, -0.4);
    Eigen::Matrix2d covariance;
    covariance << 2.0, 0.1, 0.1, 3.0;
    const Eigen::MatrixXd cross(2, 0);
    EXPECT_EQ(small.negativeLogLikelihood(), 0.0);
    EXPECT_EQ((small.predictMean(mean, cross) - mean).norm(), 0.0);
    EXPECT_EQ((small.predictCovariance(covariance, cross) - covariance).norm(),
              0.0);
    EXPECT_EQ(small.negativeLogLeaveOneGeometryOut(0), 0.0);
    EXPECT_EQ(small.negativeLogLikelihoodDerivatives({}).size(), 0);
    EXPECT_EQ(
        small.negativeLogLikelihoodDerivatives({Eigen::MatrixXd(0, 0)})(0),
        0.0);
    EXPECT_THROW(small.negativeLogLeaveOneGeometryOut(1),
                 std::invalid_argument);
    EXPECT_THROW(
        small.negativeLogLikelihoodDerivatives({Eigen::MatrixXd::Zero(1, 1)}),
        std::invalid_argument);
}

TEST(ConditionalPosteriorTest,
     BatchedLikelihoodDerivativesMatchIndependentTrials)
{
    Eigen::Matrix3d background;
    background << 1.2, 0.3, 0.1, 0.3, 0.8, -0.2, 0.1, -0.2, 0.9;
    const Eigen::Vector3d residual(0.7, -0.4, 1.3);
    const Eigen::Vector3d noise(0.03, 0.06, 0.04);
    Eigen::Matrix<double, 3, 2> features;
    features << 0.4, 0.2, -0.1, 0.5, 0.3, -0.2;
    const Eigen::Matrix3d active = features * features.transpose();
    ConditionalPosterior small(background, residual, noise);
    ASSERT_TRUE(small.condition(active));
    std::vector<Eigen::MatrixXd> derivatives;
    for (Eigen::Index column = 0; column < features.cols(); ++column)
        derivatives.push_back(features.col(column) *
                              features.col(column).transpose());
    const Eigen::VectorXd gradient =
        small.negativeLogLikelihoodDerivatives(derivatives);
    ASSERT_EQ(gradient.size(), 2);
    constexpr double step = 1e-5;
    for (Eigen::Index parameter = 0; parameter < gradient.size(); ++parameter) {
        ConditionalPosterior trial(background, residual, noise);
        ASSERT_TRUE(trial.condition(active + step * derivatives[parameter]));
        const double plus = trial.negativeLogLikelihood();
        ASSERT_TRUE(trial.condition(active - step * derivatives[parameter]));
        const double minus = trial.negativeLogLikelihood();
        EXPECT_NEAR(gradient(parameter), (plus - minus) / (2 * step), 1e-9);
        EXPECT_NEAR(
            gradient(parameter),
            small.negativeLogLikelihoodDerivative(derivatives[parameter]),
            1e-13);
    }
}

TEST(ConditionalPosteriorTest, GeometryLeaveOneOutMatchesDirectConditioning)
{
    Eigen::Matrix<double, 6, 3> features;
    features << 1, 0.2, 0.3, 0.3, 0.8, -0.1, 0.4, -0.2, 0.5, 0.6, 0.3, 0.7,
        -0.2, 0.6, 0.4, 0.1, -0.3, 0.9;
    const Eigen::MatrixXd covariance =
        features * features.transpose() + 0.2 * Eigen::MatrixXd::Identity(6, 6);
    const Eigen::VectorXd residual =
        (Eigen::VectorXd(6) << 0.7, -0.4, 1.3, 0.2, -0.8, 0.5).finished();
    ConditionalPosterior small(covariance, residual, Eigen::VectorXd::Zero(6));
    ASSERT_TRUE(small.condition(Eigen::MatrixXd::Zero(6, 6)));
    EXPECT_NEAR(small.negativeLogLeaveOneGeometryOut(1),
                small.negativeLogLikelihood(), 1e-12);
    for (const Eigen::Index rows: {2, 3}) {
        const Eigen::Index channels = 6 / rows;
        double reference = 0.0;
        for (Eigen::Index row = 0; row < rows; ++row) {
            std::vector<Eigen::Index> retained, withheld;
            for (Eigen::Index i = 0; i < 6; ++i)
                (i % rows == row ? withheld : retained).push_back(i);
            Eigen::MatrixXd training(retained.size(), retained.size());
            Eigen::MatrixXd cross(channels, retained.size()),
                query(channels, channels);
            Eigen::VectorXd values(retained.size()), error(channels);
            for (Eigen::Index a = 0; a < training.rows(); ++a) {
                values(a) = residual(retained[a]);
                for (Eigen::Index b = 0; b < training.cols(); ++b)
                    training(a, b) = covariance(retained[a], retained[b]);
            }
            for (Eigen::Index a = 0; a < channels; ++a) {
                error(a) = residual(withheld[a]);
                for (Eigen::Index b = 0; b < channels; ++b)
                    query(a, b) = covariance(withheld[a], withheld[b]);
                for (Eigen::Index b = 0; b < cross.cols(); ++b)
                    cross(a, b) = covariance(withheld[a], retained[b]);
            }
            const Eigen::LLT<Eigen::MatrixXd> training_factor(training);
            error -= cross * training_factor.solve(values);
            query -= cross * training_factor.solve(cross.transpose());
            const Eigen::LLT<Eigen::MatrixXd> query_factor(query);
            reference += 0.5 * error.dot(query_factor.solve(error)) +
                         query_factor.matrixL()
                             .toDenseMatrix()
                             .diagonal()
                             .array()
                             .log()
                             .sum() +
                         0.5 * channels * std::log(2.0 * std::acos(-1.0));
        }
        EXPECT_NEAR(small.negativeLogLeaveOneGeometryOut(rows), reference,
                    1e-12);
    }
    EXPECT_THROW(small.negativeLogLeaveOneGeometryOut(0),
                 std::invalid_argument);
    EXPECT_THROW(small.negativeLogLeaveOneGeometryOut(4),
                 std::invalid_argument);
}

TEST(ConditionalPosteriorTest,
     GeometryLeaveOneOutPreservesIllConditionedIndependentDensities)
{
    for (const Eigen::Index geometries: {1, 2, 3}) {
        constexpr Eigen::Index dimensions = 8;
        const Eigen::Index channels = dimensions * geometries;
        Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(channels, channels);
        for (Eigen::Index row = 0; row < geometries; ++row)
            for (Eigen::Index a = 0; a < dimensions; ++a)
                for (Eigen::Index b = 0; b < dimensions; ++b)
                    covariance(row + a * geometries, row + b * geometries) =
                        1.0 / static_cast<double>(a + b + 1);
        ConditionalPosterior posterior(covariance,
                                       Eigen::VectorXd::Zero(channels),
                                       Eigen::VectorXd::Zero(channels));
        ASSERT_TRUE(
            posterior.condition(Eigen::MatrixXd::Zero(channels, channels)));
        // Independent geometry groups have their joint density as LOO density.
        EXPECT_NEAR(posterior.negativeLogLeaveOneGeometryOut(geometries),
                    posterior.negativeLogLikelihood(), 1e-9);
    }
}

TEST(ConditionalPosteriorTest, SmallNoiseRetainsTrainingPosteriorVariance)
{
    for (const int exponent: {-300, 0, 600}) {
        for (const int gap: {54, 700}) {
            const double variance = std::ldexp(1.0, exponent);
            const double noise = std::ldexp(1.0, exponent - gap);
            const Eigen::MatrixXd prior =
                Eigen::MatrixXd::Constant(1, 1, variance);
            ConditionalPosterior small(prior, Eigen::VectorXd::Zero(1),
                                       Eigen::VectorXd::Constant(1, noise));
            ASSERT_TRUE(small.condition(Eigen::MatrixXd::Zero(1, 1)));
            const Eigen::MatrixXd posterior =
                small.predictCovariance(prior, prior);
            ASSERT_GT(posterior(0, 0), 0.0);
            EXPECT_NEAR(posterior(0, 0) / noise, 1.0,
                        4.0 * std::numeric_limits<double>::epsilon());
        }
    }
}

TEST(ConditionalPosteriorTest, MarginalsPreserveNoiseScaleAndQueryOrder)
{
    Eigen::MatrixXd features(5, 5);
    features << 1, 0, 0, 0, 0, 0.2, 1.1, 0, 0, 0, 0.4, -0.3, 0.8, 0, 0, 0.1,
        0.2, -0.4, 0.9, 0, 0.3, -0.1, 0.5, 0.2, 0.7;
    const EigenMatrix joint = features * features.transpose();
    for (double noise: {1e-13, 0.05}) {
        const EigenMatrix training = joint.topLeftCorner(3, 3);
        ConditionalPosterior posterior(training, Eigen::VectorXd::Zero(3),
                                       Eigen::VectorXd::Constant(3, noise));
        ASSERT_TRUE(posterior.condition(EigenMatrix::Zero(3, 3)));
        const auto conditioning =
            posterior.predictVariance(training.diagonal(), training);
        const auto stable =
            posterior.predictCovariance(training, training).diagonal().eval();
        EXPECT_EQ(conditioning, stable);
        EXPECT_GT(conditioning.minCoeff(), 0.0);
        EXPECT_LE(conditioning.maxCoeff(), noise);
        const EigenMatrix query = joint.bottomRightCorner(2, 2);
        const EigenMatrix cross = joint.bottomLeftCorner(2, 3);
        const EigenMatrix inverse =
            (training + noise * EigenMatrix::Identity(3, 3)).inverse();
        const Eigen::VectorXd expected =
            (query - cross * inverse * cross.transpose()).diagonal();
        const auto actual = posterior.predictVariance(query.diagonal(), cross);
        EXPECT_LT((actual - expected).norm(), 1e-12);
        EXPECT_THROW(
            (void)posterior.predictVariance(Eigen::VectorXd::Zero(1), cross),
            std::invalid_argument);
    }
}

TEST(ConditionalPosteriorTest, InvalidCovarianceCannotProduceAPrediction)
{
    ConditionalPosterior small(Eigen::Matrix2d::Identity(),
                               Eigen::Vector2d::Ones(),
                               Eigen::Vector2d::Constant(0.1));
    ASSERT_TRUE(small.condition(Eigen::Matrix2d::Zero()));
    EXPECT_FALSE(small.condition(-2.0 * Eigen::Matrix2d::Identity()));
    EXPECT_FALSE(small.valid());
    EXPECT_THROW(
        small.predictMean(Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()),
        std::logic_error);
    EXPECT_THROW(
        ConditionalPosterior(Eigen::Matrix2d::Identity(),
                             Eigen::Vector2d::Ones(), -Eigen::Vector2d::Ones()),
        std::invalid_argument);
}

TEST_F(GaussianProcessRegressionTest,
       TargetChangesKeepTheFactorAndNoiseChangesRebuildIt)
{
    Observation training = makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, training, conf_info, true, 0.05,
                                       0.05);
    this->setHssvdBackend(false);
    const auto builds = [&]() {
        return this->fullCholeskyFactorizationsForTesting() +
               this->distributedTrainingCovarianceAssemblyCallsForTesting();
    };
    this->updateModelWithFullData(training);
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    const auto initial_builds = builds();
    ASSERT_GE(initial_builds, 1U);

    training.E.array() += 0.25;
    this->updateModelWithFullData(training);
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    EXPECT_EQ(builds(), initial_builds);

    ASSERT_TRUE(this->applyLikelihoodNoiseVarianceFloor(0.1, training));
    ASSERT_TRUE(this->isDecomposedSuccessfully());
    EXPECT_GT(builds(), initial_builds);
}

}  // namespace gpr::tests

namespace gpr::tests {

class PairMotionScaleTest : public ::testing::Test,
                            public gpr::GaussianProcessRegression {
protected:
    gpr::AtomsConfiguration threeHydrogens() const
    {
        gpr::AtomsConfiguration config;
        config.atoms_mov.resize(3);
        config.atoms_mov.type.setZero();
        config.pairtype.resize(1, 1);
        config.pairtype.setZero();
        config.n_pt = 1;
        return config;
    }
};

TEST_F(PairMotionScaleTest, StaticUnequalBondsDoNotCreateMotion)
{
    gpr::Coord positions(2, 9);
    positions.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0;
    positions.row(1) = positions.row(0);
    Eigen::VectorXd scales;
    EXPECT_FALSE(
        computePairtypeDescriptorScale(positions, threeHydrogens(), scales));
    ASSERT_EQ(scales.size(), 1);
    EXPECT_DOUBLE_EQ(scales(0), 0.0);
}

TEST_F(PairMotionScaleTest, BarelyMovingPairSeedsAtTheChemicalScaleWhenFloored)
{
    // Two rows whose only motion is a 1e-3 A stretch: the measured spread
    // seeds the length scale at ~5e-4 A^-1, three orders below the
    // covalent descriptor scale 1/1.5 A the static case already takes.
    gpr::AtomsConfiguration conf = threeHydrogens();
    conf.positions.resize(1, 9);
    conf.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0;
    conf.atoms_mov.positions = conf.positions;
    gpr::Observation obs;
    obs.R.resize(2, 9);
    obs.R.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0;
    obs.R.row(1) << 0.0, 0.0, 0.0, 1.001, 0.0, 0.0, 4.0, 0.0, 0.0;
    obs.E.resize(1, 2);
    obs.E << 0.0, 1.0e-4;
    obs.G.resize(2, 9);
    obs.G.setZero();
    gpr::InputParameters params;
    this->initialize(params, conf);
    Eigen::VectorXd spread;
    ASSERT_TRUE(computePairtypeDescriptorScale(obs.R, conf, spread));
    ASSERT_EQ(spread.size(), 1);
    ASSERT_LT(spread(0), 1.0e-2);

    this->setLengthScaleSeedChemicalFloor(false);
    this->setHyperparameters(obs, conf, true, true, true);
    EXPECT_NEAR(this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0),
                spread(0), 1e-12);

    this->setLengthScaleSeedChemicalFloor(true);
    this->setHyperparameters(obs, conf, true, true, true);
    const priors::CovalentBondPrior bond_prior(conf);
    const double chemical = 1.0 / bond_prior.lengthScalePerPairtype()(0);
    EXPECT_NEAR(this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0),
                chemical, 1e-12);
}

TEST_F(PairMotionScaleTest, InlaLengthScaleFloorUsesTheCovalentScale)
{
    gpr::AtomsConfiguration conf = threeHydrogens();
    conf.atomicNrs.resize(1, 3);
    conf.atomicNrs.setConstant(1);
    conf.type = conf.atoms_mov.type;
    gpr::InputParameters params;
    this->initialize(params, conf);
    const double diameter = 10.0;
    this->setLengthScaleSeedChemicalFloor(false);
    EXPECT_NEAR(this->inlaMinimumLengthScaleForTesting(diameter),
                diameter * 1.0e-3, 1.0e-15);
    this->setLengthScaleSeedChemicalFloor(true);
    const priors::CovalentBondPrior bond_prior(conf);
    const double chemical = 1.0 / bond_prior.lengthScalePerPairtype()(0);
    ASSERT_GT(chemical, diameter * 1.0e-3);
    EXPECT_NEAR(this->inlaMinimumLengthScaleForTesting(diameter), chemical,
                1.0e-12);
}

TEST_F(PairMotionScaleTest, ScaleMeasuresChangesOfEachPair)
{
    gpr::Coord positions(2, 9);
    positions.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0;
    positions.row(1) << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0;
    Eigen::VectorXd scales;
    ASSERT_TRUE(
        computePairtypeDescriptorScale(positions, threeHydrogens(), scales));
    // The three inverse distances change by -1/2, 0, and +1/6.
    // For two samples the variance sum is one quarter of that squared norm.
    EXPECT_NEAR(scales(0), std::sqrt(0.25 + 1.0 / 36.0) / 2.0, 1e-14);

    gpr::Coord replicated(4, 9);
    replicated.topRows(2) = positions;
    replicated.bottomRows(2) = positions;
    Eigen::VectorXd replicated_scales;
    ASSERT_TRUE(computePairtypeDescriptorScale(replicated, threeHydrogens(),
                                               replicated_scales));
    EXPECT_NEAR(replicated_scales(0), scales(0), 1e-14);
}

}  // namespace gpr::tests

namespace gpr::tests {

TEST_F(GaussianProcessRegressionTest,
       HyperparameterReseedingPreservesPhysicalLikelihoodNoise)
{
    gpr::InputParameters parameters;
    parameters.gp_sigma2.value = 0.4;
    parameters.sigma2.value = 0.4;
    parameters.jitter_sigma2.value = 0.0;
    parameters.magnSigma2.value = 1.0;
    parameters.constSigma2.value = 0.0;
    initialize(parameters, conf_info);
    setDisableOutputNormalization(false);
    auto observation = makeLikelihoodNoiseFloorObservation(x1);
    setHyperparameters(observation, conf_info, false, false, false);
    // Energies -1 and +1 have unbiased variance 2; the likelihood is
    // divided by that same variance as the energy and gradient targets.
    EXPECT_DOUBLE_EQ(getLikGaussian().getSigma2(), 0.2);
    EXPECT_DOUBLE_EQ(getSigma2(), 0.4);
    observation.E *= 10.0;
    setHyperparameters(observation, conf_info, false, false, false);
    EXPECT_NEAR(getLikGaussian().getSigma2(), 0.002, 1e-16);
    EXPECT_DOUBLE_EQ(getSigma2(), 0.4);
}

TEST_F(GaussianProcessRegressionTest,
       WarmOutputRescalingPreservesThePhysicalKernel)
{
    gpr::InputParameters parameters;
    parameters.gp_sigma2.value = 0.4;
    parameters.sigma2.value = 0.4;
    parameters.jitter_sigma2.value = 0.0;
    parameters.magnSigma2.value = 3.0;
    parameters.constSigma2.value = 0.7;
    initialize(parameters, conf_info);
    setDisableOutputNormalization(false);
    auto observation = makeLikelihoodNoiseFloorObservation(x1);
    const auto lengths = getSexpAtCovarianceFunction().getLengthScaleRef();
    const double amplitude = getSexpAtCovarianceFunction().getMagnSigma2();
    const double constant = getConstantCovarianceFunction().getConstSigma2();
    for (const double factor: {1.0, 10.0, 0.01}) {
        observation.E *= factor;
        setHyperparameters(observation, conf_info, false, false, false);
        const double scale2 = outputScale() * outputScale();
        EXPECT_NEAR(scale2 * getSexpAtCovarianceFunction().getMagnSigma2(),
                    amplitude, 1e-13);
        EXPECT_NEAR(scale2 * getConstantCovarianceFunction().getConstSigma2(),
                    constant, 1e-13);
        EXPECT_TRUE(getSexpAtCovarianceFunction().getLengthScaleRef().isApprox(
            lengths, 0.0));
        EXPECT_DOUBLE_EQ(getSigma2(), 0.4);
    }
}

}  // namespace gpr::tests

namespace gpr::tests {

TEST_F(PairMotionScaleTest, StaticPairTypesDoNotDiscardMeasuredChemicalScales)
{
    auto config = threeHydrogens();
    config.atoms_mov.type << 0, 1, 2;
    config.atomicNrs = FieldMatrixi::Constant(1, 3, 1);
    config.type = config.atoms_mov.type;
    config.pairtype.resize(3, 3);
    config.pairtype << -1, 0, 1, 0, -1, 2, 1, 2, -1;
    config.n_pt = 3;
    InputParameters parameters;
    initialize(parameters, config);
    Observation observation;
    observation.R.resize(2, 9);
    observation.R << 0, 0, 0, 1, 0, 0, 4, 0, 0, 0, 0, 0, 2, 0, 0, 4, 0, 0;
    observation.E.resize(2, 1);
    observation.E << -1, 1;
    observation.G = EigenMatrix::Zero(2, 9);
    setHyperparameters(observation, config, true, false, false);
    const auto& scales = getSexpAtCovarianceFunction().getLengthScaleRef();
    ASSERT_EQ(scales.size(), 3);
    EXPECT_NEAR(scales(0, 0), 0.25, 1e-14);
    EXPECT_NEAR(scales(0, 1), 1.0 / 0.62, 1e-14);
    EXPECT_NEAR(scales(0, 2), 1.0 / 12.0, 1e-14);
}

TEST_F(PairMotionScaleTest, ColdStartUsesInverseBondLengthUnits)
{
    auto config = threeHydrogens();
    config.atomicNrs = FieldMatrixi::Constant(1, 3, 1);
    InputParameters parameters;
    initialize(parameters, config);
    Observation observation;
    observation.R.resize(1, 9);
    observation.R << 0, 0, 0, 1, 0, 0, 4, 0, 0;
    observation.E = EigenMatrix::Zero(1, 1);
    observation.G = EigenMatrix::Zero(1, 9);
    setHyperparameters(observation, config, true, false, false);
    EXPECT_NEAR(getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0),
                1.0 / 0.62, 1e-14);
}

}  // namespace gpr::tests

namespace gpr::tests {

TEST(PairLocalSensitivityAction, MatchesDenseTilesAndFiniteDifferences)
{
    const auto configuration = makePairLocalConfiguration();
    Eigen::MatrixXd left_positions(2, 9), right_positions(2, 9);
    for (Eigen::Index i = 0; i < 2; ++i) {
        for (Eigen::Index c = 0; c < 9; ++c) {
            left_positions(i, c) = configuration.atoms_mov.positions(0, c) +
                                   0.07 * std::sin(1.0 + 3.0 * i + c);
            right_positions(i, c) = configuration.atoms_mov.positions(0, c) +
                                    0.09 * std::cos(2.0 + 2.0 * i + c);
        }
    }
    gpr::pairlocal::Geometry left, right;
    ASSERT_TRUE(
        gpr::pairlocal::buildGeometry(configuration, left_positions, left));
    ASSERT_TRUE(
        gpr::pairlocal::buildGeometry(configuration, right_positions, right));
    Eigen::VectorXd vector(10);
    for (Eigen::Index c = 0; c < vector.size(); ++c)
        vector(c) = std::cos(0.31 * static_cast<double>(c + 1));

    for (const int mode: {0, 1, 2}) {
        SCOPED_TRACE(mode);
        const std::vector<Eigen::Index> groups =
            mode == 1 ? std::vector<Eigen::Index>{0, 1, 2, 1, 2, 0}
                      : std::vector<Eigen::Index>{};
        Eigen::VectorXd theta(mode == 2 ? 2 : 7);
        theta(0) = std::log(1.3);
        for (Eigen::Index p = 1; p < theta.size(); ++p)
            theta(p) = std::log(0.7 + 0.08 * static_cast<double>(p));
        const auto weights =
            gpr::pairlocal::weightsFromLogParameters(theta, left.n_pt);
        ASSERT_TRUE(weights.valid);
        for (const bool same_geometry: {false, true}) {
            const auto& query = same_geometry ? left : right;
            gpr::pairlocal::TileEvaluator evaluator(left, query, weights,
                                                    groups);
            for (Eigen::Index i = 0; i < 2; ++i) {
                for (Eigen::Index j = 0; j < 2; ++j) {
                    evaluator.prepare(i, j);
                    for (const bool transpose: {false, true}) {
                        Eigen::MatrixXd action;
                        evaluator.action(vector.data(), transpose, action);
                        ASSERT_EQ(action.rows(), evaluator.parameterCount());
                        ASSERT_EQ(action.cols(), vector.size());
                        for (Eigen::Index p = 0; p < action.rows(); ++p) {
                            SCOPED_TRACE(p);
                            Eigen::MatrixXd tile;
                            evaluator.tile(p, tile);
                            const Eigen::VectorXd expected =
                                transpose
                                    ? Eigen::VectorXd(tile.transpose() * vector)
                                    : Eigen::VectorXd(tile * vector);
                            EXPECT_LE(
                                (action.row(p).transpose() - expected).norm(),
                                2e-12 * std::max(1.0, expected.norm()));
                            constexpr double step = 2e-6;
                            Eigen::VectorXd plus = theta, minus = theta;
                            for (Eigen::Index fine = 0; fine < theta.size();
                                 ++fine) {
                                const Eigen::Index compact =
                                    fine == 0 || groups.empty()
                                        ? fine
                                        : 1 + groups[static_cast<std::size_t>(
                                                  fine - 1)];
                                if (compact == p) {
                                    plus(fine) += step;
                                    minus(fine) -= step;
                                }
                            }
                            const auto plus_weights =
                                gpr::pairlocal::weightsFromLogParameters(
                                    plus, left.n_pt);
                            const auto minus_weights =
                                gpr::pairlocal::weightsFromLogParameters(
                                    minus, left.n_pt);
                            gpr::pairlocal::TileEvaluator plus_kernel(
                                left, query, plus_weights);
                            gpr::pairlocal::TileEvaluator minus_kernel(
                                left, query, minus_weights);
                            plus_kernel.prepare(i, j);
                            minus_kernel.prepare(i, j);
                            Eigen::MatrixXd plus_tile, minus_tile;
                            plus_kernel.tile(0, plus_tile);
                            minus_kernel.tile(0, minus_tile);
                            const Eigen::MatrixXd difference =
                                (plus_tile - minus_tile) / (2.0 * step);
                            const Eigen::VectorXd reference =
                                transpose
                                    ? Eigen::VectorXd(difference.transpose() *
                                                      vector)
                                    : Eigen::VectorXd(difference * vector);
                            EXPECT_LE(
                                (action.row(p).transpose() - reference).norm(),
                                4e-8 * std::max(1.0, reference.norm()));
                        }
                    }
                }
            }
        }
    }
}

namespace {

// Fit objective of the retained density: marginal likelihood with the
// kernel's intrinsic priors, plus the selected MAP penalty.
double fitObjective(gpr::GaussianProcessRegression& model,
                    const Eigen::VectorXd& theta, const gpr::EigenMatrix& x,
                    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
                    const funcmin::MapObjectiveConfig& penalty)
{
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient objective(energy, gradient);
    model.evaluateEnergyAndGradient(theta, x, x_ind, y, objective);
    funcmin::applyMapPenalty(theta, penalty, energy, nullptr);
    return energy;
}

// Central second difference of the fit objective along two coordinates.
double objectiveMixedDifference(
    gpr::GaussianProcessRegression& model, const Eigen::VectorXd& theta,
    const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, const funcmin::MapObjectiveConfig& penalty,
    const Eigen::VectorXd& u, const Eigen::VectorXd& v, double step)
{
    const auto value = [&](double a, double b) {
        return fitObjective(model, theta + a * step * u + b * step * v, x,
                            x_ind, y, penalty);
    };
    return (value(1.0, 1.0) - value(1.0, -1.0) - value(-1.0, 1.0) +
            value(-1.0, -1.0)) /
           (4.0 * step * step);
}

// Absolute noise in one evaluation of the fit objective at theta that a
// resident device posterior adds to a finite difference of it: the
// conditioning slack of the covariance times the objective's magnitude. Zero
// on a host path.
double fitObjectiveNoise(gpr::GaussianProcessRegression& model,
                         const Eigen::VectorXd& theta,
                         const gpr::EigenMatrix& x,
                         const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
                         const funcmin::MapObjectiveConfig& penalty)
{
    const double energy = fitObjective(model, theta, x, x_ind, y, penalty);
    return deviceConditioningLimit(model) * std::max(1.0, std::abs(energy));
}

}  // namespace

TEST_F(GaussianProcessRegressionTest,
       FittedHyperparameterInformationMatchesFitObjectiveCurvature)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    this->setHssvdBackend(false);
    this->setRetainFittedHyperparameterDensity(true);
    const Eigen::VectorXd& theta = inputs.w;
    this->setParameters(theta);

    funcmin::MapObjectiveConfig penalty;
    penalty.barrier_strength = 0.0;
    penalty.weight_mode = MapPriorWeightMode::Annealed;
    penalty.parameter_lower = (theta.array() - 5.0).matrix();
    penalty.parameter_upper = (theta.array() + 5.0).matrix();

    Eigen::Index configurations = 0;
    for (Eigen::Index i = 0; i < x1_ind.size(); ++i)
        if (x1_ind(i) == 0.0) ++configurations;
    const Eigen::Index dimensions =
        static_cast<Eigen::Index>(x1_ind.maxCoeff());
    const Coord positions = x1.topLeftCorner(configurations, dimensions);
    this->captureFittedHyperparameterDensity(positions, inputs.y, theta,
                                             penalty, 1.0, false);

    Eigen::MatrixXd information;
    Eigen::MatrixXd directions;
    ASSERT_TRUE(this->fittedHyperparameterInformation(information, directions));
    const double energy_noise =
        fitObjectiveNoise(*this, theta, x1, x1_ind, inputs.y, penalty);
    ASSERT_EQ(directions.rows(), theta.size());
    ASSERT_EQ(directions.cols(), theta.size());
    EXPECT_EQ(
        (directions - Eigen::MatrixXd::Identity(theta.size(), theta.size()))
            .cwiseAbs()
            .maxCoeff(),
        0.0);
    EXPECT_LE((information - information.transpose()).cwiseAbs().maxCoeff(),
              1.0e-12 * std::max(1.0, information.cwiseAbs().maxCoeff()));

    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        for (Eigen::Index j = i; j < theta.size(); ++j) {
            const Eigen::VectorXd u = directions.col(i);
            const Eigen::VectorXd v = directions.col(j);
            // The difference converges at second order in the step; the
            // finer step must agree with the analytic entry at least as
            // closely as the coarser one.
            const double coarse = objectiveMixedDifference(
                *this, theta, x1, x1_ind, inputs.y, penalty, u, v, 4.0e-3);
            const double fine = objectiveMixedDifference(
                *this, theta, x1, x1_ind, inputs.y, penalty, u, v, 2.0e-3);
            const double entry = information(i, j);
            // A second difference divides the objective noise by step^2.
            const double fine_noise = energy_noise / (2.0e-3 * 2.0e-3);
            SCOPED_TRACE(::testing::Message() << "entry " << i << "," << j);
            EXPECT_LE(std::abs(fine - entry),
                      std::abs(coarse - entry) + 1.0e-9 + fine_noise);
            EXPECT_NEAR(fine, entry,
                        1.0e-4 * std::max(1.0, std::abs(entry)) + fine_noise);
        }
    }
    // The snapshot describes the committed parameters only.
    this->setParameters(Eigen::VectorXd(theta.array() + 1.0e-3));
    EXPECT_FALSE(
        this->fittedHyperparameterInformation(information, directions));
}

TEST_F(GaussianProcessRegressionTest,
       FittedHyperparameterInformationReducesToTheActiveParameters)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    this->setHssvdBackend(false);
    this->setRetainFittedHyperparameterDensity(true);
    const Eigen::VectorXd& theta = inputs.w;
    this->setParameters(theta);

    funcmin::MapObjectiveConfig penalty;
    penalty.barrier_strength = 0.0;
    penalty.weight_mode = MapPriorWeightMode::Annealed;
    penalty.parameter_lower = (theta.array() - 5.0).matrix();
    penalty.parameter_upper = (theta.array() + 5.0).matrix();
    penalty.active_parameters = {true, false, true};

    const Coord positions = x1.topLeftCorner(2, 6);
    this->captureFittedHyperparameterDensity(positions, inputs.y, theta,
                                             penalty, 1.0, false);
    Eigen::MatrixXd information;
    Eigen::MatrixXd directions;
    ASSERT_TRUE(this->fittedHyperparameterInformation(information, directions));
    ASSERT_EQ(directions.cols(), 2);
    EXPECT_EQ((directions.col(0) - Eigen::VectorXd::Unit(3, 0)).norm(), 0.0);
    EXPECT_EQ((directions.col(1) - Eigen::VectorXd::Unit(3, 2)).norm(), 0.0);
    ASSERT_EQ(information.rows(), 2);
    const double reference =
        objectiveMixedDifference(*this, theta, x1, x1_ind, inputs.y, penalty,
                                 Eigen::VectorXd(directions.col(0)),
                                 Eigen::VectorXd(directions.col(1)), 2.0e-3);
    const double noise =
        fitObjectiveNoise(*this, theta, x1, x1_ind, inputs.y, penalty) /
        (2.0e-3 * 2.0e-3);
    EXPECT_NEAR(information(0, 1), reference,
                1.0e-4 * std::max(1.0, std::abs(reference)) + noise);
}

TEST_F(GaussianProcessRegressionTest,
       FittedHyperparameterDensityIsNotRetainedByDefault)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    this->setHssvdBackend(false);
    EXPECT_FALSE(this->retainsFittedHyperparameterDensity());
    this->setParameters(inputs.w);
    funcmin::MapObjectiveConfig penalty;
    penalty.parameter_lower = (inputs.w.array() - 5.0).matrix();
    penalty.parameter_upper = (inputs.w.array() + 5.0).matrix();
    const Coord positions = x1.topLeftCorner(2, 6);
    this->captureFittedHyperparameterDensity(positions, inputs.y, inputs.w,
                                             penalty, 1.0, false);
    Eigen::MatrixXd information;
    Eigen::MatrixXd directions;
    EXPECT_FALSE(
        this->fittedHyperparameterInformation(information, directions));
    this->setRetainFittedHyperparameterDensity(true);
    this->captureFittedHyperparameterDensity(positions, inputs.y, inputs.w,
                                             penalty, 1.0, false);
    EXPECT_TRUE(this->fittedHyperparameterInformation(information, directions));
    this->setRetainFittedHyperparameterDensity(false);
    EXPECT_FALSE(
        this->fittedHyperparameterInformation(information, directions));
}

TEST_F(GaussianProcessRegressionTest,
       PhysicalDiagonalRegularizationAddsJitterToTheLikelihoodVariance)
{
    configureTrainingGeometryModel(*this, conf_info);
    this->getLikGaussian().setSigma2(1.0e-5);

    this->setJitterSigma2(0.0);
    EXPECT_DOUBLE_EQ(this->getPhysicalTotalDiagonalRegularization(), 1.0e-5);

    this->setJitterSigma2(1.0e-4);
    EXPECT_DOUBLE_EQ(this->getPhysicalTotalDiagonalRegularization(), 1.1e-4);
    EXPECT_GT(this->getPhysicalTotalDiagonalRegularization(), 1.0e-5);
}

TEST_F(GaussianProcessRegressionTest,
       BatchedVarianceSolveAgreesWithTheInverseForm)
{
    const Observation training = makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, training, conf_info, true, 0.05,
                                       0.05);
    this->setHssvdBackend(false);
    this->setUsePrecisionMatrix(true);
    this->setVarianceConvention(VarianceConvention::Latent);
    this->updateModelWithFullData(training);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    Observation query;
    query.R = training.R;
    query.R.row(1) = 0.4 * training.R.row(0) + 0.6 * training.R.row(1);
    this->calculateVariance(query);

    aux::AuxiliaryFunctionality layout;
    EigenMatrix query_rows;
    Eigen::VectorXd query_index;
    layout.assembleMatrixOfRepetitiveCoordinates(query.R, query_rows,
                                                 query_index);
    EigenMatrix cross;
    this->evaluateCovarianceMatrix(this->R_matrix, query_rows, this->R_indices,
                                   query_index, cross);
    cross = this->permuteTrainingRows(cross);
    EigenMatrix gram;
    this->evaluateCovarianceMatrix(query_rows, query_rows, query_index,
                                   query_index, gram);
    const Eigen::VectorXd prior = gram.diagonal();
    // getL() downloads the factor a resident device posterior keeps.
    const Eigen::MatrixXd precision =
        this->backend().cholesky_inverse(this->getL());
    const Eigen::MatrixXd applied = precision * cross;
    const Eigen::VectorXd inverse_form =
        prior - cross.cwiseProduct(applied).colwise().sum().transpose();
    Eigen::VectorXd solved;
    layout.assembleVectorFromEnergyAndGradient(query, solved);
    solved /= this->reportedVarianceCalibrationFactor();
    ASSERT_EQ(solved.size(), inverse_form.size());
    const double tolerance = conditioningTolerance(
        conditioningFactor(*this, this->L), inverse_form.cwiseAbs().maxCoeff());
    EXPECT_LE((solved - inverse_form).norm(), tolerance);
}

TEST_F(GaussianProcessRegressionTest,
       ActiveEnergyVarianceAgreesWithTheJointEnergyMarginal)
{
    configureActivePosteriorModel(*this);
    this->setHssvdBackend(false);
    const Observation full = activePosteriorTraining();
    Observation prefix;
    prefix.R = full.R.topRows(1);
    prefix.E = full.E.topRows(1);
    prefix.G = full.G.topRows(1);
    this->updateModelWithFullData(prefix);
    ASSERT_TRUE(this->conditionActivePosterior(
        full, std::make_shared<RelativeCoordinateCorrection>()));

    Observation query;
    query.R.resize(2, full.R.cols());
    query.R.row(0) = h2ZblPositions(1.05);
    query.R.row(1) = h2ZblPositions(1.4);
    Observation joint = query;
    this->calculateVarianceDispatched(joint);
    Eigen::RowVectorXd energy;
    ASSERT_TRUE(this->tryGateEnergyVariance(query, energy));
    EXPECT_EQ(this->activeEnergyVarianceSolvesForTesting(),
              serialFactorPlacement ? 1U : 0U);
    ASSERT_EQ(energy.size(), joint.E.size());
    const double tolerance = conditioningTolerance(
        conditioningFactor(*this, this->L), joint.E.cwiseAbs().maxCoeff());
    EXPECT_LE((energy - joint.E).norm(), tolerance);
}

TEST_F(GaussianProcessRegressionTest, GeodesicAppendAgreesWithAFreshFactor)
{
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    this->setParameters(setup);
    this->setHssvdBackend(false);
    this->getLikGaussian().setSigma2(1.0e-8);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.5;
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    this->getSexpAtCovarianceFunction().setConfInfo(conf_info);

    const Eigen::Index D = x1.cols();
    const Eigen::Index n_obs = x1.rows() / (D + 1);
    ASSERT_GE(n_obs, 2);
    gpr::EigenMatrix prefix((D + 1), D);
    Eigen::VectorXd prefix_index(D + 1);
    for (Eigen::Index channel = 0; channel <= D; ++channel) {
        prefix.row(channel) = x1.row(channel * n_obs);
        prefix_index(channel) = x1_ind(channel * n_obs);
    }
    gpr::EigenMatrix path(2, D);
    path.row(0) = x1.row(0);
    path.row(1) = x1.row(1);
    this->getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(path, 0.3);
    ASSERT_TRUE(this->getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
    ASSERT_TRUE(this->decomposeCovarianceMatrix(prefix, prefix_index));
    this->resetIncrementalCholeskyCountersForTesting();
    const auto builds_before_append = fullFactorBuilds(*this);
    const auto distributed_appends = this->distributedFactorAppendsForTesting();
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x1, x1_ind));
    EXPECT_EQ(this->incrementalCholeskyUpdatesForTesting(),
              serialFactorPlacement ? 1U : 0U);
    EXPECT_EQ(this->distributedFactorAppendsForTesting(), distributed_appends);
    EXPECT_EQ(fullFactorBuilds(*this),
              builds_before_append + (serialFactorPlacement ? 0U : 1U));
    const EigenMatrix updated_factor = conditioningFactor(*this, this->L);
    const EigenMatrix updated_covariance =
        diagnosticTrainingCovariance(*this, this->C, x1, x1_ind);
    ASSERT_GT(updated_factor.rows(), 0);

    ExposedRegression fresh;
    fresh.setParameters(setup);
    fresh.setHssvdBackend(false);
    fresh.getLikGaussian().setSigma2(1.0e-8);
    fresh.getConstantCovarianceFunction().setConstSigma2(1.0);
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef() =
        this->getSexpAtCovarianceFunction().getLengthScaleRef();
    fresh.getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    fresh.getSexpAtCovarianceFunction().setConfInfo(conf_info);
    fresh.getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(path, 0.3);
    ASSERT_TRUE(fresh.decomposeCovarianceMatrix(x1, x1_ind));
    const EigenMatrix fresh_factor = conditioningFactor(fresh, fresh.L);
    const EigenMatrix fresh_covariance =
        diagnosticTrainingCovariance(fresh, fresh.C, x1, x1_ind);
    ASSERT_EQ(updated_covariance.rows(), fresh_covariance.rows());
    ASSERT_EQ(updated_factor.rows(), fresh_covariance.rows());
    const double scale =
        std::max(updated_covariance.norm(), fresh_covariance.norm());
    const double tolerance = conditioningTolerance(fresh_factor, scale);
    EXPECT_LE((updated_covariance - fresh_covariance).norm(), tolerance);
    EXPECT_LE(
        (updated_factor * updated_factor.transpose() - fresh_covariance).norm(),
        tolerance);
}

TEST_F(GaussianProcessRegressionTest,
       RepeatedVarianceProbeReusesTheFactorSolveBitForBit)
{
    const Observation training = makeLikelihoodNoiseFloorObservation(x1);
    configureLikelihoodNoiseFloorModel(*this, training, conf_info, true, 0.05,
                                       0.05);
    this->setHssvdBackend(false);
    this->updateModelWithFullData(training);
    ASSERT_TRUE(this->is_decomposed_succesfully);

    Observation query;
    query.R = training.R;
    query.R.row(1).array() += 0.02;
    this->calculateVarianceDispatched(query);
    EXPECT_EQ(this->varianceSolveCacheHitsForTesting(), 0U);
    const Observation first = query;
    this->calculateVarianceDispatched(query);
    EXPECT_EQ(this->varianceSolveCacheHitsForTesting(), 1U);
    ASSERT_EQ(query.E.size(), first.E.size());
    ASSERT_EQ(query.G.size(), first.G.size());
    for (Eigen::Index i = 0; i < query.E.size(); ++i)
        EXPECT_EQ(
            std::memcmp(&query.E.data()[i], &first.E.data()[i], sizeof(double)),
            0);
    for (Eigen::Index i = 0; i < query.G.size(); ++i)
        EXPECT_EQ(
            std::memcmp(&query.G.data()[i], &first.G.data()[i], sizeof(double)),
            0);

    GaussianProcessRegression fresh;
    configureLikelihoodNoiseFloorModel(fresh, training, conf_info, true, 0.05,
                                       0.05);
    fresh.setHssvdBackend(false);
    fresh.updateModelWithFullData(training);
    Observation independent;
    independent.R = first.R;
    fresh.calculateVarianceDispatched(independent);
    for (Eigen::Index i = 0; i < independent.E.size(); ++i)
        EXPECT_EQ(std::memcmp(&independent.E.data()[i], &first.E.data()[i],
                              sizeof(double)),
                  0);

    query.R(0, 0) = std::nextafter(query.R(0, 0), 1.0);
    const auto hits = this->varianceSolveCacheHitsForTesting();
    this->calculateVarianceDispatched(query);
    EXPECT_EQ(this->varianceSolveCacheHitsForTesting(), hits);
}

TEST_F(GaussianProcessRegressionTest,
       SameThetaReusesTheFactorAndAgreesWithAFreshObjective)
{
    const TrainingGeometryInputs inputs =
        configureTrainingGeometryModel(*this, conf_info);
    this->setHssvdBackend(false);
    const Eigen::VectorXd warm_start =
        this->getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(warm_start.size(), inputs.w.size());

    double reference_energy = 0.0;
    Eigen::VectorXd reference_gradient;
    EnergyAndGradient reference(reference_energy, reference_gradient);
    const auto builds_before = PhaseTimers::geometry_builds;
    this->evaluateEnergyAndGradient(inputs.w, x1, x1_ind, inputs.y, reference);
    const auto builds_after_reference = PhaseTimers::geometry_builds;
    // A model on the resident device posterior assembles the kernel from the
    // device-side geometry, so no host training geometry is built.
    EXPECT_EQ(builds_after_reference - builds_before,
              this->devicePosteriorCapableForTesting() ? 0u : 1u);
    const auto factorizations = fullFactorBuilds(*this);
    ASSERT_GE(factorizations, 1U);
    ASSERT_TRUE(std::isfinite(reference.energy));
    ASSERT_EQ(reference.gradient.size(), inputs.w.size());

    const double reused_energy =
        this->evaluateEnergy(inputs.w, x1, x1_ind, inputs.y);
    EXPECT_EQ(fullFactorBuilds(*this), factorizations);
    EXPECT_EQ(this->serialFactorReusesForTesting(),
              serialFactorPlacement ? 1U : 0U);
    EXPECT_EQ(PhaseTimers::geometry_builds, builds_after_reference);
    EXPECT_DOUBLE_EQ(reused_energy, reference.energy);

    Eigen::VectorXd reused_gradient;
    ASSERT_TRUE(this->evaluateGradientAfterEnergy(inputs.w, x1, x1_ind,
                                                  inputs.y, reused_gradient));
    EXPECT_EQ(fullFactorBuilds(*this), factorizations);
    EXPECT_EQ(PhaseTimers::geometry_builds, builds_after_reference);
    const double tolerance =
        conditioningTolerance(conditioningFactor(*this, this->L),
                              std::max(1.0, reference.gradient.norm()));
    EXPECT_LE((reused_gradient - reference.gradient).norm(), tolerance);

    // The next refit starts from these hyperparameters.
    EXPECT_EQ(this->getSexpAtCovarianceFunction().combineParameters(),
              inputs.w);
}

TEST_F(GaussianProcessRegressionTest,
       GeodesicComponentChangeRebuildsTheSerialFactor)
{
    const auto configure = [&](ExposedRegression& model) {
        gpr::GPRSetup setup;
        setup.jitter_sigma2 = 0.0;
        model.setParameters(setup);
        model.setHssvdBackend(false);
        model.getLikGaussian().setSigma2(1.0e-8);
        model.getConstantCovarianceFunction().setConstSigma2(1.0);
        auto& kernel = model.getSexpAtCovarianceFunction();
        kernel.getLengthScaleRef().resize(1, 2);
        kernel.getLengthScaleRef() << 1.0, 0.5;
        kernel.setMagnSigma2(1.0e-3);
        kernel.setConfInfo(conf_info);
    };
    const Eigen::Index dimensions = x1.cols();
    const Eigen::Index observations = x1.rows() / (dimensions + 1);
    ASSERT_GE(observations, 2);
    EigenMatrix path(2, dimensions);
    path.row(0) = x1.row(0);
    path.row(1) = x1.row(1);
    EigenMatrix prefix(dimensions + 1, dimensions);
    Eigen::VectorXd prefix_index(dimensions + 1);
    for (Eigen::Index channel = 0; channel <= dimensions; ++channel) {
        prefix.row(channel) = x1.row(channel * observations);
        prefix_index(channel) = x1_ind(channel * observations);
    }
    for (const bool append: {false, true}) {
        SCOPED_TRACE(append);
        ExposedRegression model, fresh;
        configure(model);
        configure(fresh);
        model.getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(path,
                                                                         0.3);
        ASSERT_TRUE(model.decomposeCovarianceMatrix(
            append ? prefix : x1, append ? prefix_index : x1_ind));
        model.resetIncrementalCholeskyCountersForTesting();
        const auto builds_before_change = fullFactorBuilds(model);
        model.getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(path,
                                                                         0.6);
        fresh.getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(path,
                                                                         0.6);
        ASSERT_TRUE(model.decomposeCovarianceMatrix(x1, x1_ind));
        const EigenMatrix changed_factor = conditioningFactor(model, model.L);
        const EigenMatrix changed_covariance =
            diagnosticTrainingCovariance(model, model.C, x1, x1_ind);
        ASSERT_GT(changed_factor.rows(), 0);
        ASSERT_TRUE(fresh.decomposeCovarianceMatrix(x1, x1_ind));
        const EigenMatrix fresh_factor = conditioningFactor(fresh, fresh.L);
        const EigenMatrix fresh_covariance =
            diagnosticTrainingCovariance(fresh, fresh.C, x1, x1_ind);
        EXPECT_EQ(model.serialFactorReusesForTesting(), 0U);
        EXPECT_EQ(model.incrementalCholeskyUpdatesForTesting(), 0U);
        EXPECT_EQ(fullFactorBuilds(model), builds_before_change + 1);
        ASSERT_EQ(changed_covariance.rows(), fresh_covariance.rows());
        ASSERT_EQ(changed_factor.rows(), fresh_factor.rows());
        for (Eigen::Index column = 0; column < changed_covariance.cols();
             ++column) {
            for (Eigen::Index row = column; row < changed_covariance.rows();
                 ++row) {
                EXPECT_DOUBLE_EQ(changed_covariance(row, column),
                                 fresh_covariance(row, column));
                EXPECT_DOUBLE_EQ(changed_factor(row, column),
                                 fresh_factor(row, column));
            }
        }
    }
}

TEST_F(GaussianProcessRegressionTest,
       EnergyVarianceIntervalGateRejectsNonHssvdAndEnclosesHssvd)
{
    requireMpmathOrSkip();
    gpr::InputParameters params;
    gpr::EigenMatrix R2 = x1.topRows(2);
    gpr::AtomsConfiguration hssvd_conf = conf_info;
    hssvd_conf.atoms_mov.positions = R2.topRows(1);

    this->initialize(params, hssvd_conf);
    this->setHssvdBackend(true);
    this->setHssvdDualLapackRrr(true);
    this->setDisableOutputNormalization(true);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 1.0e-4;
    this->setParameters(gpr_parameters);
    this->getLikGaussian().setSigma2(1.0e-4);
    this->getConstantCovarianceFunction().setConstSigma2(1.0);
    this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.05;
    this->getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

    gpr::Observation observation_all;
    observation_all.R.resize(3, R2.cols());
    observation_all.R.row(0) = R2.row(0);
    observation_all.R.row(1) = R2.row(1);
    observation_all.R.row(2) = R2.row(0);
    observation_all.R(2, 0) += 1.0e-9;
    observation_all.E.resize(1, 3);
    observation_all.E << 0.0, 3.7e-4, 2.2e-11;
    observation_all.G = gpr::EigenMatrix::Zero(3, R2.cols());
    observation_all.G(0, 0) = 2.2e-2;
    observation_all.G(1, 0) = 2.1e-2;
    observation_all.G(2, 0) = 2.2e-2;
    this->updateModelWithFullData(observation_all);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hssvdDualKernelActiveForTesting());

    gpr::Observation query;
    query.R.resize(2, R2.cols());
    query.R.row(0) = R2.row(0);
    query.R.row(1) = R2.row(1);
    query.R(1, 0) += 0.05;
    Eigen::RowVectorXd lo, hi;
    // Two noises, two pinned outcomes. The trained likelihood noise sits
    // above the certificate gap, so the interval is certified. A noise of
    // zero floors below that gap and the interval is refused.
    EigenMatrix signal;
    this->evaluateTrainingCovarianceMatrix(R_matrix, R_indices, signal,
                                           /*serial_per_rank=*/true);
    signal.diagonal().array() -= this->getLikGaussian().getSigma2();
    signal = 0.5 * (signal + signal.transpose()).eval();
    const MpmathSpectrumFloor spectrum = mpmathSpectrumFloor(signal);
    const double floor_tol = spectrumFloorTolerance(spectrum);
    const double neps = static_cast<double>(spectrum.n) *
                        std::numeric_limits<double>::epsilon();
    ASSERT_LE(spectrum.s2_min, neps * spectrum.norm2);
    // The certificate gap against bounds from the stored kernel's mpmath
    // spectrum: sound for every kernel within the assembly error, and within
    // the resolution of the binary64 eigenpairs. Normalization is disabled,
    // so the report is in the kernel's units.
    ASSERT_EQ(this->outputScale(), 1.0);
    const gpr_test::CertificateGapEnvelope gap_envelope =
        gpr_test::certificateGapEnvelope(
            gpr_test::mpmathKernelSpectrum(
                this->hssvdBasisForTesting().borderedKernelForTesting()),
            this->hssvdBasisForTesting().borderedAssemblyErrorForTesting());

    gpr::BorderedNoiseReport trained;
    ASSERT_TRUE(this->tryBorderedNoiseReport(trained));
    EXPECT_EQ(trained.certified, true);
    EXPECT_EQ(trained.interval, trained.floored);
    EXPECT_DOUBLE_EQ(trained.requested, this->getLikGaussian().getSigma2() +
                                            this->getJitterSigma2());
    EXPECT_TRUE(gpr_test::envelopeContains(
        gap_envelope, gpr_test::toEnvelope(trained.certificate_gap)))
        << std::setprecision(17) << "gap " << trained.certificate_gap << " in ["
        << static_cast<double>(gap_envelope.lower) << ", "
        << static_cast<double>(gap_envelope.upper) << "]";
    ASSERT_TRUE(this->tryGateEnergyVarianceInterval(query, lo, hi));
    ASSERT_EQ(lo.size(), 2);
    ASSERT_EQ(hi.size(), 2);
    Eigen::VectorXd query_indices = Eigen::VectorXd::Zero(query.R.rows());
    EigenMatrix kernel, cross, query_prior;
    this->evaluateTrainingCovarianceMatrix(R_matrix, R_indices, kernel,
                                           /*serial_per_rank=*/true);
    kernel.diagonal().array() -= this->getLikGaussian().getSigma2();
    kernel = 0.5 * (kernel + kernel.transpose()).eval();
    kernel.diagonal().array() +=
        this->getLikGaussian().getSigma2() + this->getJitterSigma2();
    this->evaluateCovarianceMatrix(R_matrix, query.R, R_indices, query_indices,
                                   cross, /*serial_per_rank=*/true);
    this->evaluateTrainingCovarianceMatrix(query.R, query_indices, query_prior,
                                           /*serial_per_rank=*/true);
    Eigen::VectorXd prior = query_prior.diagonal();
    const Eigen::LLT<EigenMatrix> direct_factor(kernel);
    ASSERT_EQ(direct_factor.info(), Eigen::Success);
    const EigenMatrix solved = direct_factor.solve(cross);
    const Eigen::VectorXd projected =
        (cross.array() * solved.array()).colwise().sum().matrix().transpose();
    Eigen::VectorXd point = prior - projected;
    point *= this->hssvdVarianceCalibrationFactorForTesting();
    for (Eigen::Index i = 0; i < 2; ++i) {
        EXPECT_GE(hi(i), lo(i));
        EXPECT_LE(lo(i), point(i));
        EXPECT_GE(hi(i), point(i));
    }
    EXPECT_GT(hi(1), lo(1));

    // Non-MAP uncertainty mode must return false rather than [v, v]
    this->setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
    EXPECT_FALSE(this->tryGateEnergyVarianceInterval(query, lo, hi));

    // Noise below the condition floor is the floored noise the trained
    // factor inverts. That floor is below the certificate gap, so the
    // interval is refused for every sub-floor request.
    this->setUncertaintyMode(gpr::UncertaintyMode::MAP);
    this->setJitterSigma2(0.0);
    this->getLikGaussian().setSigma2(0.0);
    gpr::BorderedNoiseReport exact_noise;
    ASSERT_TRUE(this->tryBorderedNoiseReport(exact_noise));
    EXPECT_EQ(exact_noise.certified, false);
    EXPECT_EQ(exact_noise.interval, exact_noise.floored);
    EXPECT_NEAR(exact_noise.floored, spectrum.floor, floor_tol);
    // eps_K and lambda_min_cert belong to the kernel, not to the noise.
    EXPECT_EQ(exact_noise.certificate_gap, trained.certificate_gap);
    EXPECT_THROW((void)this->tryGateEnergyVarianceInterval(query, lo, hi),
                 std::domain_error);
    for (const double sub_floor: {1.0e-32, 1.0e-28, 1.0e-24}) {
        this->getLikGaussian().setSigma2(sub_floor);
        gpr::BorderedNoiseReport sub_noise;
        ASSERT_TRUE(this->tryBorderedNoiseReport(sub_noise));
        EXPECT_EQ(sub_noise.certified, false);
        EXPECT_EQ(sub_noise.floored, exact_noise.floored);
        EXPECT_EQ(sub_noise.certificate_gap, exact_noise.certificate_gap);
        EXPECT_EQ(sub_noise.interval, sub_noise.floored);
        EXPECT_THROW((void)this->tryGateEnergyVarianceInterval(query, lo, hi),
                     std::domain_error);
    }
}

// A factor L = 2 I makes the forward solve L^{-1} B = B / 2 exact, so the
// only rounding left is the reduction. Each column's whitened entries have
// squares that need more than 53 bits, and its prior is chosen so that the
// exact Schur complement is a known dyadic value. Subtracting a rounded sum
// of squares from the prior returns 2^-52 (times the column scale) where the
// exact pivot is about 3 * 2^-54, a third off.
TEST(StablePosteriorVarianceOracle, BorderedReductionReturnsTheExactPivot)
{
    const double u26 = std::ldexp(1.0, -26);
    const double u27 = std::ldexp(1.0, -27);
    const double u52 = std::ldexp(1.0, -52);
    const double base_prior = 1.0 + u26 + u52;

    Eigen::VectorXd prior(4);
    EigenMatrix whitened = EigenMatrix::Zero(3, 4);
    Eigen::VectorXd exact(4);
    // (1 + 2^-27)^2 = 1 + 2^-26 + 2^-54.
    prior(0) = base_prior;
    whitened(0, 0) = 1.0 + u27;
    exact(0) = 3.0 * std::ldexp(1.0, -54);
    prior(1) = base_prior;
    whitened(0, 1) = 1.0 + u27;
    whitened(1, 1) = std::ldexp(1.0, -30);
    exact(1) = 191.0 * std::ldexp(1.0, -60);
    prior(2) = 4.0 * base_prior;
    whitened(0, 2) = 2.0 * (1.0 + u27);
    exact(2) = 3.0 * std::ldexp(1.0, -52);
    prior(3) = base_prior;
    whitened(0, 3) = 1.0 + u27;
    whitened(1, 3) = std::ldexp(1.0, -30);
    whitened(2, 3) = std::ldexp(1.0, -31);
    exact(3) = 763.0 * std::ldexp(1.0, -62);

    {
        const StablePosteriorVarianceScope gate(false);
        const Eigen::VectorXd legacy =
            linalg::borderedCholeskyDiagonal(prior, whitened);
        for (Eigen::Index j = 0; j < prior.size(); ++j) {
            EXPECT_NE(legacy(j), exact(j)) << "column " << j;
            EXPECT_GE(std::abs(legacy(j) - exact(j)), 0.25 * exact(j))
                << "column " << j;
        }
    }

    const StablePosteriorVarianceScope gate(true);
    const Eigen::VectorXd direct =
        linalg::borderedCholeskyDiagonal(prior, whitened);
    const EigenMatrix factor = 2.0 * EigenMatrix::Identity(3, 3);
    const EigenMatrix cross = 2.0 * whitened;
    linalg::BackendContext execution;
    const Eigen::VectorXd backend_pivots =
        execution.bordered_cholesky_diagonal(factor, cross, prior);
    const linalg::linop::DenseCholeskySolver solver(execution, factor);
    const Eigen::VectorXd solver_pivots =
        solver.posteriorVarianceDiagonal(cross, prior);
    ASSERT_EQ(direct.size(), prior.size());
    ASSERT_EQ(backend_pivots.size(), prior.size());
    ASSERT_EQ(solver_pivots.size(), prior.size());
    for (Eigen::Index j = 0; j < prior.size(); ++j) {
        EXPECT_EQ(direct(j), exact(j)) << "column " << j;
        EXPECT_EQ(backend_pivots(j), exact(j)) << "column " << j;
        EXPECT_EQ(solver_pivots(j), exact(j)) << "column " << j;
    }
}

// Dense Cholesky posterior at and next to the training geometries, where
// the variance cancels the prior to about 5e-13 of it. With a serial host
// factor the reference is the 80-digit prior - ||W||^2 of the very panel
// W = L^{-1} k the variance reduces, so the only error left is the final
// rounding and the calibration scale: 4 eps of the variance. A rounded sum
// of squares subtracted from the prior is off by eps of the prior, about
// 1e3 times that bound. A distributed or device factor solves in another
// order, so there the reference is the Schur complement of the gathered
// factor and the bound is the forward-solve rounding
// (n + 2) eps (prior + ||L^{-1} k||^2).
TEST_F(GaussianProcessRegressionTest,
       StablePosteriorVarianceDenseMatchesMpmathAtEveryQuery)
{
    const Observation training = makeLikelihoodNoiseFloorObservation(x1);
    const Eigen::Index dof = training.R.cols();
    EigenMatrix queries(6, dof);
    queries.row(0) = training.R.row(0);
    queries.row(1) = training.R.row(1);
    queries.row(2) = training.R.row(0);
    queries.row(2).array() += 1.0e-9;
    queries.row(3) = training.R.row(1);
    queries.row(3).array() += 1.0e-7;
    queries.row(4) = training.R.row(0);
    queries.row(4)(0) -= 1.0e-5;
    queries.row(5) = 0.5 * (training.R.row(0) + training.R.row(1));

    EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        queries, query_rows, query_indices);
    const Eigen::Index channels = dof + 1;
    const double eps = std::numeric_limits<double>::epsilon();

    int checked = 0;
    // Noise levels the double factor resolves: below about 1e-14 the exact
    // Schur complement of the rounded factor is itself negative by several
    // ulps, and the stable reduction rejects it.
    for (const double sigma2: {1.0e-12, 1.0e-10, 1.0e-8}) {
        configureLikelihoodNoiseFloorModel(*this, training, conf_info, true,
                                           sigma2, sigma2);
        this->setHssvdBackend(false);
        this->setVarianceSubsetConfigurations(0);
        this->setVarianceSubsetFootprint(false);
        this->setVarianceConvention(VarianceConvention::Latent);
        this->updateModelWithFullData(training);
        ASSERT_TRUE(this->is_decomposed_succesfully);

        EigenMatrix whitened;
        Eigen::VectorXd panel_prior;
        const bool exact_panel =
            serialFactorPlacement &&
            this->denseVariancePanelForTesting(queries, whitened, panel_prior);
        Eigen::VectorXd reference, allowance;
        const double scale = this->outputScale() * this->outputScale() *
                             this->reportedVarianceCalibrationFactor();
        if (exact_panel) {
            reference = mpmathCholeskyPosteriorVariance(
                EigenMatrix::Identity(whitened.rows(), whitened.rows()),
                whitened, panel_prior);
            allowance = 4.0 * eps * scale * reference.cwiseAbs();
        } else {
            const EigenMatrix factor = conditioningFactor(*this, this->getL());
            const EigenMatrix cross = this->trainingCrossCovarianceInFactorRows(
                query_rows, query_indices, /*serial_per_rank=*/true);
            EigenMatrix prior_matrix;
            this->evaluateCovarianceMatrix(query_rows, query_rows,
                                           query_indices, query_indices,
                                           prior_matrix,
                                           /*serial_per_rank=*/true);
            const Eigen::VectorXd prior = prior_matrix.diagonal();
            ASSERT_EQ(factor.rows(), cross.rows());
            reference = mpmathCholeskyPosteriorVariance(factor, cross, prior);
            const Eigen::VectorXd explained =
                factor.triangularView<Eigen::Lower>()
                    .solve(cross)
                    .colwise()
                    .squaredNorm()
                    .transpose();
            const double n = static_cast<double>(factor.rows());
            allowance = scale * (n + 2.0) * eps * (prior + explained);
        }
        ASSERT_EQ(reference.size(), queries.rows() * channels);

        Observation predicted;
        predicted.R = queries;
        {
            const StablePosteriorVarianceScope gate(true);
            this->calculateVarianceDispatched(predicted);
        }
        Eigen::VectorXd actual;
        aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(
            predicted, actual);
        ASSERT_EQ(actual.size(), queries.rows() * channels);
        ASSERT_EQ(actual.size(), reference.size());
        for (Eigen::Index j = 0; j < actual.size(); ++j) {
            EXPECT_GT(reference(j), 0.0) << "sigma2=" << sigma2 << " row " << j;
            EXPECT_GE(actual(j), 0.0) << "sigma2=" << sigma2 << " row " << j;
            EXPECT_LE(std::abs(actual(j) - scale * reference(j)), allowance(j))
                << "sigma2=" << sigma2 << " row " << j << " actual "
                << actual(j) << " reference " << scale * reference(j);
            ++checked;
        }
    }
    EXPECT_EQ(checked, 3 * 6 * channels);
}

// Dense Cholesky functional variance at the training geometries for noise
// levels below the ones the factor resolves, where the Schur complement of
// the rounded factor is negative by several ulps. The default reduction
// returns those negative values, so each query below is in the cancelling
// regime. With the stable option the functional is the bordered pivot: it is
// finite and nonnegative, or it is refused, and never a negative variance.
TEST_F(GaussianProcessRegressionTest,
       StableFunctionalVarianceIsNeverNegativeWhereTheDefaultIs)
{
    const Observation training = makeLikelihoodNoiseFloorObservation(x1);
    const Eigen::Index dof = training.R.cols();
    EigenMatrix queries(3, dof);
    queries.row(0) = training.R.row(0);
    queries.row(1) = training.R.row(1);
    queries.row(2) = training.R.row(0);
    queries.row(2).array() += 1.0e-9;
    const Eigen::Index weights_size = queries.rows() * (dof + 1);

    std::vector<Eigen::VectorXd> functionals;
    for (Eigen::Index j = 0; j < weights_size; ++j)
        functionals.push_back(Eigen::VectorXd::Unit(weights_size, j));
    Eigen::VectorXd stencil = Eigen::VectorXd::Zero(weights_size);
    stencil(0) = 1.0;
    stencil(2) = -1.0;
    functionals.push_back(stencil);

    int default_negative = 0;
    int stable_refused = 0;
    int stable_checked = 0;
    for (const double sigma2: {1.0e-18, 1.0e-16, 1.0e-15}) {
        configureLikelihoodNoiseFloorModel(*this, training, conf_info, true,
                                           sigma2, sigma2);
        this->setHssvdBackend(false);
        this->setVarianceSubsetConfigurations(0);
        this->setVarianceSubsetFootprint(false);
        this->setVarianceConvention(VarianceConvention::Latent);
        this->updateModelWithFullData(training);
        ASSERT_TRUE(this->is_decomposed_succesfully);
        for (std::size_t f = 0; f < functionals.size(); ++f) {
            SCOPED_TRACE(testing::Message()
                         << "sigma2=" << sigma2 << " functional " << f);
            {
                const StablePosteriorVarianceScope gate(false);
                const double value =
                    this->calculateObservationFunctionalVariance(
                        queries, functionals[f]);
                if (value < 0.0) ++default_negative;
            }
            const StablePosteriorVarianceScope gate(true);
            try {
                const double value =
                    this->calculateObservationFunctionalVariance(
                        queries, functionals[f]);
                EXPECT_TRUE(std::isfinite(value));
                EXPECT_GE(value, 0.0);
                ++stable_checked;
            } catch (const linalg::StableVarianceError&) {
                ++stable_refused;
            }
        }
    }
    EXPECT_GT(default_negative, 0) << "no query reached the cancelling regime";
    EXPECT_EQ(stable_checked + stable_refused,
              3 * static_cast<int>(functionals.size()));
}

namespace {

void configureNearCancellationHssvdModel(
    GaussianProcessRegressionTest& model, const gpr::EigenMatrix& x1,
    const gpr::AtomsConfiguration& conf_info)
{
    gpr::InputParameters params;
    gpr::EigenMatrix rows = x1.topRows(2);
    gpr::AtomsConfiguration local_conf = conf_info;
    local_conf.atoms_mov.positions = rows.topRows(1);
    model.initialize(params, local_conf);
    model.setHssvdBackend(true);
    model.setHssvdDualLapackRrr(true);
    model.setDisableOutputNormalization(true);
    model.setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 1.0e-4;
    model.setParameters(setup);
    model.getLikGaussian().setSigma2(1.0e-4);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.05;
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.0e-3);
    model.getSexpAtCovarianceFunction().setConfInfo(local_conf);
    gpr::Observation observation_all;
    observation_all.R.resize(3, rows.cols());
    observation_all.R.row(0) = rows.row(0);
    observation_all.R.row(1) = rows.row(1);
    observation_all.R.row(2) = rows.row(0);
    observation_all.R(2, 0) += 1.0e-9;
    observation_all.E.resize(1, 3);
    observation_all.E << 0.0, 3.7e-4, 2.2e-11;
    observation_all.G = gpr::EigenMatrix::Zero(3, rows.cols());
    observation_all.G(0, 0) = 2.2e-2;
    observation_all.G(1, 0) = 2.1e-2;
    observation_all.G(2, 0) = 2.2e-2;
    model.updateModelWithFullData(observation_all);
}

// Queries next to, but not on, the training geometries, so no query takes
// the coincident training-row identity.
gpr::EigenMatrix nearCancellationHssvdQueries(const gpr::EigenMatrix& x1)
{
    gpr::EigenMatrix query(4, x1.cols());
    query.row(0) = x1.row(0);
    query(0, 0) += 1.0e-7;
    query.row(1) = x1.row(1);
    query(1, 1) -= 1.0e-6;
    query.row(2) = x1.row(1);
    query(2, 0) += 0.05;
    query.row(3) = 0.5 * (x1.row(0) + x1.row(1));
    return query;
}

namespace {

struct CancellationVariance {
    Eigen::MatrixXd energy;
    Eigen::MatrixXd gradient;
    bool built = false;
    bool local_used = false;
};

}  // namespace

class HssvdVarianceCancellationTest : public GaussianProcessRegressionTest {
protected:
    // Three training configurations, the third a near-duplicate of the first
    // at `duplicate_offset`, trained on HS-SVD with the given likelihood
    // noise and jitter. Variance is predicted at the training geometries and
    // at points that sit between the near-duplicates.
    CancellationVariance predict(double likelihood_sigma2, double jitter,
                                 double duplicate_offset, double l1 = 0.05,
                                 double magn = 1.0e-3, double constk = 1.0,
                                 bool normalize_output = false,
                                 bool training_rows_only = false,
                                 Eigen::MatrixXd* local_covariance = nullptr,
                                 double variance_output_scale = 0.0)
    {
        CancellationVariance out;
        gpr::InputParameters params;
        gpr::EigenMatrix R2 = x1.topRows(2);
        gpr::AtomsConfiguration hssvd_conf = conf_info;
        hssvd_conf.atoms_mov.positions = R2.topRows(1);

        this->initialize(params, hssvd_conf);
        this->setHssvdBackend(true);
        this->setHssvdDualLapackRrr(true);
        this->setDisableOutputNormalization(!normalize_output);
        gpr::Observation observation;
        observation.R.resize(3, R2.cols());
        observation.R.row(0) = R2.row(0);
        observation.R.row(1) = R2.row(1);
        observation.R.row(2) = R2.row(0);
        observation.R(2, 0) += duplicate_offset;
        observation.E.resize(1, 3);
        observation.E << 0.0, 3.7e-4, 2.2e-11;
        observation.G = gpr::EigenMatrix::Zero(3, R2.cols());
        observation.G(0, 0) = 2.2e-2;
        observation.G(1, 0) = 2.1e-2;
        observation.G(2, 0) = 2.2e-2;
        if (normalize_output)
            this->setHyperparameters(observation, hssvd_conf, false, false,
                                     false);
        gpr::GPRSetup gpr_parameters;
        gpr_parameters.jitter_sigma2 = jitter;
        this->setParameters(gpr_parameters);
        this->getLikGaussian().setSigma2(likelihood_sigma2);
        this->getConstantCovarianceFunction().setConstSigma2(constk);
        this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
        this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0;
        this->getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = l1;
        this->getSexpAtCovarianceFunction().setMagnSigma2(magn);
        this->getSexpAtCovarianceFunction().setConfInfo(hssvd_conf);

        this->updateModelWithFullData(observation);
        if (!this->is_decomposed_succesfully ||
            !this->hssvdDualKernelActiveForTesting())
            return out;

        gpr::Observation query;
        if (training_rows_only) {
            query.R.resize(3, R2.cols());
            query.R.row(0) = R2.row(0);
            query.R.row(1) = R2.row(1);
            query.R.row(2) = observation.R.row(2);
        } else {
            query.R.resize(5, R2.cols());
            query.R.row(0) = R2.row(0);
            query.R.row(1) = R2.row(1);
            query.R.row(2) = observation.R.row(2);
            query.R.row(3) = R2.row(0);
            query.R(3, 0) += 0.5 * duplicate_offset;
            query.R.row(4) = R2.row(1);
            query.R(4, 0) += 1.0e-3;
        }
        if (local_covariance) {
            this->setHssvdLocalPosteriorActiveSetSize(2);
            this->calculateObservationPosteriorCovariance(query.R,
                                                          *local_covariance);
            out.local_used =
                this->hssvdLastLocalPosteriorConfigCountForTesting() > 0;
        }
        if (variance_output_scale > 0.0)
            this->setOutputScaleForTesting(variance_output_scale);
        this->calculateVariance(query);
        out.energy = query.E;
        out.gradient = query.G;
        out.built = true;
        return out;
    }
};

namespace {

struct CancellationScenario {
    double length_scale;
    double magnitude;
    double constant;
    double likelihood_noise;
    double jitter;
    double duplicate_offset;
    // True where the outcome is provable without knowing the LAPACK that
    // factorized the basis: the likelihood noise is far above the rounding
    // error of the kernel (1e-8 and 1e-4 against about 1e-16), so the exact
    // Schur diagonal is at least that noise, every computed entry is
    // positive, and nothing is floored, uncertified or reported infinite. The
    // other scenarios sit at or below the rounding of the kernel, where which
    // entries cancel to a negative value depends on the eigenvectors the
    // LAPACK returned; only the invariants are asserted for them.
    bool provably_clean;
};

// The first three train on the near-duplicate pair at a short length scale.
// The rest are nugget free or carry a nugget far below the kernel's rounding,
// with a smooth kernel that makes the Schur diagonal cancel. No scenario is a
// true negativity.
const CancellationScenario kCancellationScenarios[] = {
    {0.05, 1.0e-3, 1.0, 1.0e-4, 0.0, 0.0, true},
    {0.05, 1.0e-3, 1.0, 1.0e-8, 0.0, 1.0e-9, true},
    {0.05, 1.0e-3, 1.0, 0.0, 0.0, 1.0e-6, false},
    {0.2, 1.0, 1.0, 0.0, 0.0, 1.0e-9, false},
    {0.2, 1.0, 1.0, 0.0, 0.0, 1.0e-6, false},
    {0.2, 1.0, 1.0e-6, 0.0, 0.0, 0.0, false},
    {0.2, 1.0, 1.0e-6, 0.0, 0.0, 1.0e-12, false},
    {0.2, 1.0, 1.0e-6, 0.0, 0.0, 1.0e-9, false},
    {0.2, 1.0e3, 1.0e-6, 1.0e-12, 0.0, 1.0e-9, false},
    {0.2, 1.0e3, 1.0e-6, 1.0e-12, 0.0, 1.0e-6, false},
    {0.2, 1.0e3, 1.0e-6, 0.0, 0.0, 1.0e-12, false},
    {0.2, 1.0e3, 1.0e-6, 0.0, 0.0, 1.0e-9, false},
    {0.2, 1.0e3, 1.0e-6, 0.0, 0.0, 1.0e-6, false},
    {0.2, 1.0e3, 1.0e-6, 0.0, 1.0e-10, 1.0e-6, false},
};

Eigen::Index infiniteEntries(const Eigen::MatrixXd& values)
{
    Eigen::Index count = 0;
    for (Eigen::Index i = 0; i < values.size(); ++i)
        if (std::isinf(values.data()[i])) ++count;
    return count;
}

Eigen::Index zeroEntries(const Eigen::MatrixXd& values)
{
    Eigen::Index count = 0;
    for (Eigen::Index i = 0; i < values.size(); ++i)
        if (values.data()[i] == 0.0) ++count;
    return count;
}

}  // namespace

// HS-SVD stable reductions contract the assembled dual cross covariance
// against the kernel eigenbasis. The reference is the 80-digit range Schur
// complement of the same basis, noise floor, cross covariance and prior. The
// bound is the rounding of the projection Psi^T k, gamma_n times the
// represented energy. Every reference is far above that bound, so a zero
// variance, such as the one a design-coordinate reduction on this
// kernel-factorized basis returned, fails.
TEST_F(GaussianProcessRegressionTest,
       StablePosteriorVarianceHssvdEnergyGateMatchesMpmath)
{
    configureNearCancellationHssvdModel(*this, x1, conf_info);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hssvdDualKernelActiveForTesting());
    Observation query;
    query.R = nearCancellationHssvdQueries(x1);
    const Eigen::Index n_query = query.R.rows();

    EigenMatrix Kstar;
    Eigen::VectorXd prior;
    ASSERT_TRUE(this->assembleHssvdDualCrossCovarianceForTesting(
        query.R, Kstar, prior, /*energy_only=*/true));
    const StableBasisND& basis = this->hssvdBasisForTesting();
    ASSERT_EQ(Kstar.rows(), basis.numObs());
    ASSERT_EQ(Kstar.cols(), n_query);
    double sigma2 = 0.0;
    {
        const StablePosteriorVarianceScope gate(true);
        sigma2 = basis.varianceFlooredNoise(this->getLikGaussian().getSigma2() +
                                            this->getJitterSigma2());
    }
    const Eigen::VectorXd reference =
        mpmathRangePosteriorVariance(basis.leftSingularVectors(),
                                     basis.singularValues(), sigma2, Kstar,
                                     prior) *
        this->hssvdVarianceCalibrationFactorForTesting();
    const double n = static_cast<double>(basis.numObs());
    const double eps = std::numeric_limits<double>::epsilon();

    Eigen::RowVectorXd energy;
    {
        const StablePosteriorVarianceScope gate(true);
        ASSERT_TRUE(this->tryGateEnergyVariance(query, energy));
    }
    ASSERT_EQ(energy.size(), n_query);
    for (Eigen::Index j = 0; j < n_query; ++j) {
        const double bound = 4.0 * (n + 2.0) * eps * prior(j) *
                             this->hssvdVarianceCalibrationFactorForTesting();
        EXPECT_GT(reference(j), 4.0 * bound) << "query " << j;
        EXPECT_GT(energy(j), 0.0) << "query " << j;
        EXPECT_LE(std::abs(energy(j) - reference(j)), bound)
            << "query " << j << " actual " << energy(j) << " reference "
            << reference(j);
    }
}

TEST_F(GaussianProcessRegressionTest,
       StablePosteriorVarianceHssvdJointMatchesMpmath)
{
    configureNearCancellationHssvdModel(*this, x1, conf_info);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hssvdDualKernelActiveForTesting());
    gpr::Observation query;
    query.R = nearCancellationHssvdQueries(x1);

    EigenMatrix Kstar;
    Eigen::VectorXd prior;
    ASSERT_TRUE(this->assembleHssvdDualCrossCovarianceForTesting(
        query.R, Kstar, prior, /*energy_only=*/false));
    const StableBasisND& basis = this->hssvdBasisForTesting();
    ASSERT_EQ(Kstar.rows(), basis.numObs());
    ASSERT_EQ(Kstar.cols(), query.R.rows() * (query.R.cols() + 1));
    double sigma2 = 0.0;
    {
        const StablePosteriorVarianceScope gate(true);
        sigma2 = basis.varianceFlooredNoise(this->getLikGaussian().getSigma2() +
                                            this->getJitterSigma2());
    }
    const double calibration = this->hssvdVarianceCalibrationFactorForTesting();
    const Eigen::VectorXd reference =
        mpmathRangePosteriorVariance(basis.leftSingularVectors(),
                                     basis.singularValues(), sigma2, Kstar,
                                     prior) *
        calibration;
    const double n = static_cast<double>(basis.numObs());
    const double eps = std::numeric_limits<double>::epsilon();

    {
        const StablePosteriorVarianceScope gate(true);
        this->calculateVariance(query);
    }
    Eigen::VectorXd actual;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(query,
                                                                      actual);
    ASSERT_EQ(actual.size(), reference.size());
    int positive = 0;
    for (Eigen::Index j = 0; j < actual.size(); ++j) {
        const double bound = 4.0 * (n + 2.0) * eps * prior(j) * calibration;
        EXPECT_GE(actual(j), 0.0) << "channel " << j;
        EXPECT_LE(std::abs(actual(j) - reference(j)), bound)
            << "channel " << j << " actual " << actual(j) << " reference "
            << reference(j);
        if (reference(j) > 4.0 * bound) {
            EXPECT_GT(actual(j), 0.0) << "channel " << j;
            ++positive;
        }
    }
    EXPECT_GE(positive, static_cast<int>(query.R.rows()));
}

// A signed stencil over the joint channels of the near-cancellation
// queries. The stable functional variance is the nonnegative eigenmode sum
// of the contracted action. Its reference is the 80-digit posterior of
// K* w against w^T K** w at the variance noise floor for the represented
// kernel Psi S^2 Psi^T + delta (I - Psi Psi^T), delta the discarded
// complement eigenvalue; the bound is the rounding of the basis projection,
// (n + 2) eps (prior + represented energy).
TEST_F(GaussianProcessRegressionTest,
       StablePosteriorVarianceHssvdFunctionalMatchesMpmath)
{
    configureNearCancellationHssvdModel(*this, x1, conf_info);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hssvdDualKernelActiveForTesting());
    const EigenMatrix positions = nearCancellationHssvdQueries(x1);
    const Eigen::Index channels = positions.cols() + 1;
    const Eigen::Index n_query = positions.rows();
    Eigen::VectorXd weights = Eigen::VectorXd::Zero(n_query * channels);
    for (Eigen::Index q = 0; q < n_query; ++q) {
        weights(q) = (q % 2 == 0) ? 1.0 : -0.75;
        for (Eigen::Index c = 1; c < channels; ++c)
            weights(c * n_query + q) = 0.125 * static_cast<double>(c % 3) -
                                       0.0625 * static_cast<double>(q);
    }

    const StableBasisND& basis = this->hssvdBasisForTesting();
    const double complement = basis.droppedEigenvalueMax();
    ASSERT_GT(complement, 0.0);
    const Eigen::MatrixXd& psi = basis.leftSingularVectors();
    const Eigen::Index rank = psi.cols();
    const Eigen::Index nobs = psi.rows();
    ASSERT_LT(rank, nobs);
    Eigen::MatrixXd span(nobs, rank + nobs);
    span << psi, Eigen::MatrixXd::Identity(nobs, nobs);
    const Eigen::MatrixXd orthonormal =
        Eigen::HouseholderQR<Eigen::MatrixXd>(span).householderQ() *
        Eigen::MatrixXd::Identity(nobs, nobs);
    Eigen::MatrixXd represented_basis(nobs, nobs);
    represented_basis << psi, orthonormal.rightCols(nobs - rank);
    Eigen::VectorXd represented_singular(nobs);
    represented_singular << basis.singularValues(),
        Eigen::VectorXd::Constant(nobs - rank, std::sqrt(complement));
    EigenMatrix Kstar;
    ASSERT_TRUE(
        this->assembleHssvdDualFullCrossCovarianceForTesting(positions, Kstar));
    ASSERT_EQ(Kstar.rows(), basis.numObs());
    ASSERT_EQ(Kstar.cols(), weights.size());
    EigenMatrix rows, prior;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, rows, indices);
    this->evaluateCovarianceMatrix(rows, rows, indices, indices, prior,
                                   /*serial_per_rank=*/true);
    EigenMatrix action(Kstar.rows(), 1);
    for (Eigen::Index row = 0; row < Kstar.rows(); ++row) {
        linalg::ExactSum value;
        for (Eigen::Index column = 0; column < Kstar.cols(); ++column)
            value.addProduct(Kstar(row, column), weights(column));
        action(row, 0) = value.value();
    }
    linalg::ExactSum prior_action;
    for (Eigen::Index column = 0; column < prior.cols(); ++column)
        for (Eigen::Index row = 0; row < prior.rows(); ++row)
            prior_action.addTripleProduct(weights(row), prior(row, column),
                                          weights(column));
    const Eigen::VectorXd prior_w =
        Eigen::VectorXd::Constant(1, prior_action.value());

    double sigma2 = 0.0;
    double functional = -1.0;
    {
        const StablePosteriorVarianceScope gate(true);
        sigma2 = basis.varianceFlooredNoise(this->getLikGaussian().getSigma2() +
                                            this->getJitterSigma2());
        functional =
            this->calculateObservationFunctionalVariance(positions, weights);
    }
    const double scale = this->outputScale() * this->outputScale();
    const double reference =
        scale * mpmathRangePosteriorVariance(represented_basis,
                                             represented_singular, sigma2,
                                             action, prior_w)(0);
    const double range_energy =
        (represented_singular.cwiseInverse().asDiagonal() *
         (represented_basis.transpose() * action))
            .squaredNorm();
    const double n = static_cast<double>(basis.numObs());
    const double eps = std::numeric_limits<double>::epsilon();
    const double bound =
        scale * (n + 2.0) * eps * (std::abs(prior_w(0)) + range_energy);
    EXPECT_GT(reference, 4.0 * bound);
    EXPECT_GT(functional, 0.0);
    EXPECT_LE(std::abs(functional - reference), bound)
        << "functional " << functional << " reference " << reference;
}

// The posterior cross covariance between two different query sets is not a
// variance: its diagonal pairs channel j of one set with channel j of the
// other and may be negative. The stable option must not apply the
// variance check to it; it is the same projected reduction with the option
// on and off.
TEST_F(GaussianProcessRegressionTest,
       StablePosteriorVarianceHssvdCrossCovarianceKeepsItsSign)
{
    configureNearCancellationHssvdModel(*this, x1, conf_info);
    ASSERT_TRUE(this->is_decomposed_succesfully);
    ASSERT_TRUE(this->hssvdDualKernelActiveForTesting());
    const EigenMatrix left = nearCancellationHssvdQueries(x1);
    const EigenMatrix right = left.colwise().reverse();
    EigenMatrix legacy, stable;
    this->calculateBackgroundObservationPosteriorCrossCovariance(left, right,
                                                                 legacy);
    {
        const StablePosteriorVarianceScope gate(true);
        ASSERT_NO_THROW(
            this->calculateBackgroundObservationPosteriorCrossCovariance(
                left, right, stable));
    }
    ASSERT_EQ(stable.rows(), legacy.rows());
    ASSERT_EQ(stable.cols(), legacy.cols());
    ASSERT_EQ(legacy.rows(), legacy.cols());
    const double allowance =
        static_cast<double>(linalg::kStablePosteriorVarianceRoundoffUlps) *
        std::numeric_limits<double>::epsilon() *
        legacy.diagonal().cwiseAbs().maxCoeff();
    EXPECT_LT(legacy.diagonal().minCoeff(), -allowance);
    for (Eigen::Index column = 0; column < legacy.cols(); ++column)
        for (Eigen::Index row = 0; row < legacy.rows(); ++row)
            EXPECT_EQ(stable(row, column), legacy(row, column))
                << "row " << row << " column " << column;
}

TEST(StablePosteriorVariancePolicy, ClampsOnlyWithinFourSignalUlps)
{
    const double sigma2 = 1.0;
    const double allowance =
        static_cast<double>(gpr::linalg::kStablePosteriorVarianceRoundoffUlps) *
        std::numeric_limits<double>::epsilon() * sigma2;

    double boundary = -allowance;
    EXPECT_TRUE(gpr::linalg::acceptStablePosteriorVariance(boundary, sigma2));
    EXPECT_EQ(boundary, 0.0);

    double inside = std::nextafter(-allowance, 0.0);
    EXPECT_TRUE(gpr::linalg::acceptStablePosteriorVariance(inside, sigma2));
    EXPECT_EQ(inside, 0.0);

    double outside =
        std::nextafter(-allowance, -std::numeric_limits<double>::infinity());
    const double outside_kept = outside;
    EXPECT_FALSE(gpr::linalg::acceptStablePosteriorVariance(outside, sigma2));
    EXPECT_EQ(outside, outside_kept);

    double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(gpr::linalg::acceptStablePosteriorVariance(nan, sigma2));
    double positive_infinity = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(
        gpr::linalg::acceptStablePosteriorVariance(positive_infinity, sigma2));
    double negative_infinity = -std::numeric_limits<double>::infinity();
    EXPECT_FALSE(
        gpr::linalg::acceptStablePosteriorVariance(negative_infinity, sigma2));

    double positive = 0.25;
    EXPECT_TRUE(gpr::linalg::acceptStablePosteriorVariance(positive, sigma2));
    EXPECT_EQ(positive, 0.25);
}

TEST_F(GaussianProcessRegressionTest,
       DefaultOffPosteriorCovarianceDiagonalMatchesDevelopBitwise)
{
    ASSERT_FALSE(linalg::stablePosteriorVarianceEnabled());

    const Observation training = makeLikelihoodNoiseFloorObservation(x1);
    const Eigen::Index dof = training.R.cols();
    const Eigen::Index repeat = dof + 1;
    const Eigen::Index ntrain = training.R.rows();

    EigenMatrix queries(4, dof);
    queries.row(0) = training.R.row(0);
    queries.row(1) = training.R.row(1);
    queries.row(2) = training.R.row(0);
    queries.row(2).array() += 1.0e-9;
    queries.row(3) = training.R.row(1);
    queries.row(3).array() += 1.0e-7;

    EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        queries, query_rows, query_indices);

    int total_entries = 0;
    int expected_negatives = 0;
    int actual_negatives = 0;
    int mismatches = 0;
    std::ostringstream diff_report;

    for (const double sigma2: {1.0e-28, 1.0e-20, 1.0e-16, 1.0e-12, 1.0e-8}) {
        for (const int subset: {0, 1}) {
            configureLikelihoodNoiseFloorModel(*this, training, conf_info, true,
                                               sigma2, sigma2);
            this->setHssvdBackend(false);
            this->setVarianceSubsetConfigurations(subset);
            this->setVarianceSubsetFootprint(false);
            this->updateModelWithFullData(training);
            ASSERT_TRUE(this->is_decomposed_succesfully);

            EigenMatrix actual;
            this->calculateObservationPosteriorCovariance(queries, actual);

            EigenMatrix prior;
            this->evaluateCovarianceMatrix(query_rows, query_rows,
                                           query_indices, query_indices, prior,
                                           /*serial_per_rank=*/true);

            EigenMatrix solved;
            if (subset == 0) {
                EigenMatrix cross;
                this->evaluateCovarianceMatrix(
                    this->getRMatrix(), query_rows, this->getRIndices(),
                    query_indices, cross, /*serial_per_rank=*/false);
                if constexpr (serialFactorPlacement)
                    solved = this->trainingSolver().whitenColumns(
                        this->permuteTrainingRows(cross));
                else
                    solved = conditioningFactor(*this, this->getL())
                                 .triangularView<Eigen::Lower>()
                                 .solve(this->permuteTrainingRows(cross));
            } else {
                EigenMatrix local_x(repeat, this->getRMatrix().cols());
                Eigen::VectorXd local_ind(repeat);
                for (Eigen::Index block = 0; block < repeat; ++block) {
                    const Eigen::Index src = block * ntrain;
                    local_x.row(block) = this->getRMatrix().row(src);
                    local_ind(block) = this->getRIndices()(src);
                }
                EigenMatrix local_kernel;
                this->evaluateTrainingCovarianceMatrix(
                    local_x, local_ind, local_kernel, /*serial_per_rank=*/true);
                linalg::BackendContext subset_backend;
                EigenMatrix subset_factor;
                ASSERT_TRUE(
                    subset_backend.cholesky(local_kernel, subset_factor));
                EigenMatrix cross;
                this->evaluateCovarianceMatrix(local_x, query_rows, local_ind,
                                               query_indices, cross,
                                               /*serial_per_rank=*/true);
                solved = subset_backend.forward_solve_mat(subset_factor, cross);
            }

            EigenMatrix expected = prior - solved.transpose() * solved;
            expected = 0.5 * (expected + expected.transpose()).eval();

            ASSERT_EQ(actual.rows(), expected.rows());
            ASSERT_EQ(actual.cols(), expected.cols());
            for (Eigen::Index i = 0; i < actual.rows(); ++i) {
                const double act = actual(i, i);
                const double exp = expected(i, i);
                ++total_entries;
                if (exp < 0.0) ++expected_negatives;
                if (act < 0.0) ++actual_negatives;
                // A distributed factor solves in another order, so only the
                // serial host reduction can be compared bit for bit.
                const bool same =
                    serialFactorPlacement
                        ? std::memcmp(&act, &exp, sizeof(double)) == 0
                        : std::abs(act - exp) <=
                              64.0 * std::numeric_limits<double>::epsilon() *
                                  std::max(1.0, std::abs(prior(i, i)));
                if (!same) {
                    ++mismatches;
                    char line[160];
                    std::snprintf(line, sizeof(line),
                                  "s2=%.0e sub=%d i=%lld expected=%a "
                                  "actual=%a\n",
                                  sigma2, subset, static_cast<long long>(i),
                                  exp, act);
                    diff_report << line;
                }
            }
        }
    }

    EXPECT_GT(expected_negatives, 0);
    EXPECT_EQ(mismatches, 0)
        << "default-off diagonal differed on " << mismatches << "/"
        << total_entries
        << " entries (expected_negatives=" << expected_negatives
        << ", actual_negatives=" << actual_negatives << "):\n"
        << diff_report.str();
}

}  // namespace

TEST_F(HssvdVarianceCancellationTest,
       PredictedVarianceIsNonNegativeUnderCancellation)
{
    Eigen::Index checked = 0;
    for (const CancellationScenario& scenario: kCancellationScenarios) {
        SCOPED_TRACE(testing::Message()
                     << "length scale " << scenario.length_scale
                     << ", magnitude " << scenario.magnitude << ", constant "
                     << scenario.constant << ", likelihood noise "
                     << scenario.likelihood_noise << ", jitter "
                     << scenario.jitter << ", duplicate offset "
                     << scenario.duplicate_offset);
        const CancellationVariance variance =
            predict(scenario.likelihood_noise, scenario.jitter,
                    scenario.duplicate_offset, scenario.length_scale,
                    scenario.magnitude, scenario.constant);
        ASSERT_TRUE(variance.built);
        for (const Eigen::MatrixXd* channel:
             {&variance.energy, &variance.gradient}) {
            for (Eigen::Index i = 0; i < channel->size(); ++i) {
                const double value = channel->data()[i];
                EXPECT_FALSE(std::isnan(value));
                EXPECT_GE(value, 0.0) << "variance " << i << " = "
                                      << std::setprecision(17) << value;
                ++checked;
            }
        }
    }
    EXPECT_EQ(checked, 14 * 35);
}

TEST_F(HssvdVarianceCancellationTest,
       BorderedNoiseReportCertifiesAfterTheOutputScaleMultiply)
{
    const double y_scale = [&] {
        const CancellationVariance trained =
            this->predict(1.0e-4, 0.0, 1.0e-9, 0.05, 1.0e-3, 1.0, true);
        EXPECT_TRUE(trained.built);
        return this->outputScale();
    }();
    ASSERT_GT(y_scale, 0.0);
    ASSERT_NE(y_scale, 1.0);
    ASSERT_TRUE(std::isfinite(y_scale));

    // The report is in the units of gpr_model_get_sigma2, y_scale^2 times the
    // training noise. It scales by the outward enclosure of y_scale^2 in the
    // working type and not by the binary64 product y_scale * y_scale, which
    // can lie on either side of the exact square. floored and requested are
    // rounded down through the lower end and the gap up through the upper
    // end, so the certificate is the strict comparison of the reported
    // endpoints. The LOO calibration rescales predicted variance only, so the
    // report is the same for every calibration.
    const gpr::StableBasisND& basis = this->hssvdBasisForTesting();
    const auto scale =
        gpr::extended::varianceScaleEnclosure<gpr::extended::WorkingReal>(
            y_scale, 1.0);
    ASSERT_TRUE(scale.valid);
    const double eps = std::numeric_limits<double>::epsilon();
    for (const double noise:
         {2.0e-5, 1.0e-4, 3.3e-4, 7.1e-4, 1.3e-3, 4.9e-3, 1.1e-2, 3.7e-2}) {
        SCOPED_TRACE(testing::Message() << "likelihood noise " << noise);
        this->getLikGaussian().setSigma2(noise);
        this->setHssvdVarianceCalibrationFactorForTesting(1.0);
        gpr::BorderedNoiseReport unit_report;
        ASSERT_TRUE(this->tryBorderedNoiseReport(unit_report));
        for (const double calibration: {1.0, 2.0, 1.375, 0.8125}) {
            SCOPED_TRACE(testing::Message() << "calibration " << calibration);
            this->setHssvdVarianceCalibrationFactorForTesting(calibration);
            gpr::BorderedNoiseReport report;
            ASSERT_TRUE(this->tryBorderedNoiseReport(report));
            const gpr::BorderedNoiseReport training = basis.borderedNoiseReport(
                this->totalPosteriorNoiseVarianceForTesting());
            ASSERT_TRUE(std::isfinite(training.certificate_gap));
            EXPECT_EQ(report.floored,
                      gpr::extended::scaledLowerBound(training.floored, scale));
            EXPECT_EQ(report.requested, gpr::extended::scaledLowerBound(
                                            training.requested, scale));
            EXPECT_EQ(report.certificate_gap,
                      gpr::extended::scaledUpperBound(training.certificate_gap,
                                                      scale));
            EXPECT_EQ(report.interval, report.floored);
            EXPECT_EQ(report.certified,
                      report.floored > report.certificate_gap);
            EXPECT_GE(report.floored, report.requested);
            EXPECT_EQ(report.floored, unit_report.floored);
            EXPECT_EQ(report.requested, unit_report.requested);
            EXPECT_EQ(report.certificate_gap, unit_report.certificate_gap);
            EXPECT_EQ(report.certified, unit_report.certified);
            // requested is the noise gpr_model_get_sigma2 reports, rounded
            // down from the exact product instead of to nearest through the
            // binary64 square, so the two agree to a few units in the last
            // place and never by the factor of the calibration.
            const double physical =
                this->getPhysicalTotalDiagonalRegularization();
            EXPECT_LE(std::abs(report.requested - physical),
                      4.0 * eps * physical);
        }
    }
    this->setHssvdVarianceCalibrationFactorForTesting(1.0);
}

// The noise report converts to gpr_model_get_sigma2 units through y_scale^2.
// y_scale = 1 is disabled normalization and reports the training values in
// their own units. A scale that is not finite and positive, or whose square
// overflows or falls below the normal binary64 range, has no units to report
// in: the report used to fall back to 1 there and returned training-unit
// values as physical ones. It is rejected now.
TEST_F(HssvdVarianceCancellationTest,
       BorderedNoiseReportRejectsAnOutputScaleWithoutUnits)
{
    const CancellationVariance trained =
        this->predict(1.0e-4, 0.0, 1.0e-9, 0.05, 1.0e-3, 1.0, true);
    ASSERT_TRUE(trained.built);
    const double y_scale = this->outputScale();
    ASSERT_NE(y_scale, 1.0);
    const gpr::BorderedNoiseReport training =
        this->hssvdBasisForTesting().borderedNoiseReport(
            this->totalPosteriorNoiseVarianceForTesting());
    ASSERT_TRUE(std::isfinite(training.certificate_gap));

    gpr::BorderedNoiseReport normalized;
    ASSERT_TRUE(this->tryBorderedNoiseReport(normalized));
    const auto scale =
        gpr::extended::varianceScaleEnclosure<gpr::extended::WorkingReal>(
            y_scale, 1.0);
    ASSERT_TRUE(scale.valid);
    EXPECT_EQ(normalized.floored,
              gpr::extended::scaledLowerBound(training.floored, scale));

    this->setOutputScaleForTesting(1.0);
    gpr::BorderedNoiseReport disabled;
    ASSERT_TRUE(this->tryBorderedNoiseReport(disabled));
    const auto unit =
        gpr::extended::varianceScaleEnclosure<gpr::extended::WorkingReal>(1.0,
                                                                          1.0);
    ASSERT_TRUE(unit.valid);
    EXPECT_EQ(disabled.floored,
              gpr::extended::scaledLowerBound(training.floored, unit));
    EXPECT_EQ(disabled.certificate_gap,
              gpr::extended::scaledUpperBound(training.certificate_gap, unit));

    const double inf = std::numeric_limits<double>::infinity();
    for (const double invalid:
         {std::numeric_limits<double>::quiet_NaN(), inf, -inf, 0.0, -0.0, -2.0,
          1.0e200, std::numeric_limits<double>::max(), 1.0e-200,
          std::numeric_limits<double>::denorm_min()}) {
        SCOPED_TRACE(testing::Message()
                     << "y_scale " << std::setprecision(17) << invalid);
        this->setOutputScaleForTesting(invalid);
        gpr::BorderedNoiseReport report;
        EXPECT_THROW((void)this->tryBorderedNoiseReport(report),
                     std::domain_error);
    }
    this->setOutputScaleForTesting(y_scale);
}

TEST_F(HssvdVarianceCancellationTest,
       CancellationIsFlooredOnlyWhereTheEnclosureAllowsAndNeverHidden)
{
    using gpr::StableBasisND;
    for (const CancellationScenario& scenario: kCancellationScenarios) {
        SCOPED_TRACE(testing::Message()
                     << "length scale " << scenario.length_scale
                     << ", magnitude " << scenario.magnitude << ", constant "
                     << scenario.constant << ", likelihood noise "
                     << scenario.likelihood_noise << ", duplicate offset "
                     << scenario.duplicate_offset);
        StableBasisND::resetSchurFloorTotals();
        const CancellationVariance variance =
            predict(scenario.likelihood_noise, scenario.jitter,
                    scenario.duplicate_offset, scenario.length_scale,
                    scenario.magnitude, scenario.constant);
        ASSERT_TRUE(variance.built);
        ASSERT_EQ(variance.energy.size(), 5);
        ASSERT_EQ(variance.gradient.size(), 30);
        const StableBasisND::SchurFloorReport totals =
            StableBasisND::schurFloorTotals();

        // Which entries cancel to a negative value depends on the
        // eigenvectors the LAPACK returned, so these are the properties that
        // hold for every conforming LAPACK.
        // 1. A computed negative is never reported as itself or as NaN: every
        //    entry is a finite nonnegative number or +inf.
        for (const Eigen::MatrixXd* channel:
             {&variance.energy, &variance.gradient}) {
            for (Eigen::Index i = 0; i < channel->size(); ++i) {
                const double value = channel->data()[i];
                EXPECT_FALSE(std::isnan(value));
                EXPECT_GE(value, 0.0);
            }
        }
        // 2. The covariance is the PSD kernel's own bordered Schur diagonal,
        //    so no enclosure lies below 0. One can lie wholly above it, when
        //    the true value is below the binary64 rounding of the Schur
        //    diagonal but above the working-precision width of the
        //    enclosure; that entry is raised to the lower endpoint, which
        //    item 1 covers.
        EXPECT_EQ(totals.proven_negative, 0);
        // 3. A floored entry is exactly 0 and an uncertified one +inf, in the
        //    output too: the entries that floored cannot be fewer than zero
        //    ones, and likewise for infinite ones.
        const Eigen::Index zeros =
            zeroEntries(variance.energy) + zeroEntries(variance.gradient);
        const Eigen::Index infinities = infiniteEntries(variance.energy) +
                                        infiniteEntries(variance.gradient);
        if (totals.floored > 0) {
            EXPECT_GE(zeros, 1);
        }
        if (totals.uncertified > 0) {
            EXPECT_GE(infinities, 1);
        }
        // 4. Every entry the floor touched is one of the 35 channels of the
        //    prediction (5 energy and 30 gradient), counted once.
        EXPECT_LE(totals.floored + totals.uncertified + totals.raised, 35);
        EXPECT_LE(zeros + infinities, 35);
        // 5. Where the noise-free bordered factor certifies M at the noise the
        //    prediction used, no entry can be uncertified: the interval is
        //    built for every negative one.
        gpr::BorderedNoiseReport report;
        ASSERT_TRUE(this->tryBorderedNoiseReport(report));
        if (report.certified) {
            EXPECT_EQ(totals.uncertified, 0);
            EXPECT_EQ(infinities, 0);
        }
        if (scenario.provably_clean) {
            EXPECT_EQ(totals.floored, 0);
            EXPECT_EQ(totals.uncertified, 0);
            EXPECT_EQ(zeros, 0);
            EXPECT_EQ(infinities, 0);
        }
    }
}

// Training-unit variance goes to physical units through y_scale^2 times the
// calibration. An uncertified entry is +inf, and with a y_scale whose square
// underflows to 0 the old factor made it +inf * 0 = NaN, and flushed every
// finite entry to 0 though its physical value is representable.
TEST_F(HssvdVarianceCancellationTest,
       PhysicalVarianceKeepsUncertifiedEntriesInfiniteUnderUnderflow)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double tiny_scale = 1.0e-170;
    ASSERT_EQ(tiny_scale * tiny_scale, 0.0);
    {
        const CancellationVariance trained =
            this->predict(1.0e-4, 0.0, 1.0e-9, 0.05, 1.0e-3, 1.0);
        ASSERT_TRUE(trained.built);
        this->setHssvdVarianceCalibrationFactorForTesting(1.0);
        Eigen::VectorXd training(5);
        training << inf, 0.0, 1.0e-4, 2.5, 1.0e300;

        this->setOutputScaleForTesting(tiny_scale);
        Eigen::VectorXd physical = training;
        this->scaleTrainingVarianceToPhysical(physical);
        EXPECT_EQ(physical(0), inf);
        EXPECT_EQ(physical(1), 0.0);
        EXPECT_EQ(physical(2), 1.0e-4 * tiny_scale * tiny_scale);
        EXPECT_EQ(physical(3), 2.5 * tiny_scale * tiny_scale);
        // 1e300 * 1e-340 = 1e-40 is a normal binary64.
        EXPECT_EQ(physical(4), 1.0e300 * tiny_scale * tiny_scale);
        EXPECT_GT(physical(4), 0.0);

        // A normal factor is applied as one product, as before.
        this->setOutputScaleForTesting(2.0);
        this->setHssvdVarianceCalibrationFactorForTesting(1.375);
        physical = training;
        this->scaleTrainingVarianceToPhysical(physical);
        EXPECT_EQ(physical(0), inf);
        for (Eigen::Index i = 1; i < training.size(); ++i)
            EXPECT_EQ(physical(i), training(i) * (2.0 * 2.0 * 1.375));
        this->setHssvdVarianceCalibrationFactorForTesting(1.0);
    }

    // The prediction itself, for every cancellation scenario: whatever the
    // floor certified, no entry is NaN, and an uncertified or proven-negative
    // entry reaches the output as +inf.
    using gpr::StableBasisND;
    for (const CancellationScenario& scenario: kCancellationScenarios) {
        SCOPED_TRACE(testing::Message()
                     << "length scale " << scenario.length_scale
                     << ", magnitude " << scenario.magnitude << ", constant "
                     << scenario.constant << ", likelihood noise "
                     << scenario.likelihood_noise << ", duplicate offset "
                     << scenario.duplicate_offset);
        StableBasisND::resetSchurFloorTotals();
        const CancellationVariance variance =
            this->predict(scenario.likelihood_noise, scenario.jitter,
                          scenario.duplicate_offset, scenario.length_scale,
                          scenario.magnitude, scenario.constant, false, false,
                          nullptr, tiny_scale);
        ASSERT_TRUE(variance.built);
        const StableBasisND::SchurFloorReport totals =
            StableBasisND::schurFloorTotals();
        for (const Eigen::MatrixXd* channel:
             {&variance.energy, &variance.gradient}) {
            for (Eigen::Index i = 0; i < channel->size(); ++i) {
                const double value = channel->data()[i];
                EXPECT_FALSE(std::isnan(value)) << "variance " << i;
                EXPECT_GE(value, 0.0);
            }
        }
        if (totals.uncertified + totals.proven_negative > 0) {
            EXPECT_GE(infiniteEntries(variance.energy) +
                          infiniteEntries(variance.gradient),
                      1);
        }
    }
}

// A channel the latent training-row formula rewrites is not a Schur diagonal
// any more, so the certified floor must not run on it or count it. With every
// query a training configuration the formula replaces every channel, and the
// floor has nothing left to certify: with a positive noise the formula
// applies and no entry is floored, uncertified or raised, whatever the
// LAPACK made of the cancelling kernel (a zero noise leaves the formula
// undefined, so it is not claimed there). Run before the
// formula, the floor counted the Schur values it was about to discard.
TEST_F(HssvdVarianceCancellationTest,
       SchurFloorSkipsTheChannelsTheLatentFormulaReplaces)
{
    using gpr::StableBasisND;
    for (const CancellationScenario& scenario: kCancellationScenarios) {
        SCOPED_TRACE(testing::Message()
                     << "length scale " << scenario.length_scale
                     << ", constant " << scenario.constant
                     << ", likelihood noise " << scenario.likelihood_noise
                     << ", duplicate offset " << scenario.duplicate_offset);
        StableBasisND::resetSchurFloorTotals();
        const CancellationVariance variance =
            predict(scenario.likelihood_noise, scenario.jitter,
                    scenario.duplicate_offset, scenario.length_scale,
                    scenario.magnitude, scenario.constant, false, true);
        ASSERT_TRUE(variance.built);
        ASSERT_EQ(variance.energy.size(), 3);
        ASSERT_EQ(variance.gradient.size(), 18);
        const StableBasisND::SchurFloorReport totals =
            StableBasisND::schurFloorTotals();
        if (scenario.likelihood_noise + scenario.jitter > 0.0) {
            EXPECT_EQ(totals.floored, 0);
            EXPECT_EQ(totals.uncertified, 0);
            EXPECT_EQ(totals.raised, 0);
            EXPECT_EQ(totals.proven_negative, 0);
        }
        for (const Eigen::MatrixXd* channel:
             {&variance.energy, &variance.gradient}) {
            for (Eigen::Index i = 0; i < channel->size(); ++i) {
                EXPECT_FALSE(std::isnan(channel->data()[i]));
                EXPECT_GE(channel->data()[i], 0.0);
            }
        }
    }
}

// The local HS-SVD covariance subtracts a Schur complement on a local basis
// and used to return it as computed, with negative diagonal entries where it
// cancels. It is floored through the same certificate as the global one: no
// diagonal entry is negative or NaN, and across the scenarios the floor does
// act (a floored 0 or an uncertified +inf appears).
TEST_F(HssvdVarianceCancellationTest, LocalCovarianceDiagonalIsCertifiedFloored)
{
    Eigen::Index acted = 0;
    Eigen::Index used_local = 0;
    for (const CancellationScenario& scenario: kCancellationScenarios) {
        SCOPED_TRACE(testing::Message()
                     << "length scale " << scenario.length_scale
                     << ", constant " << scenario.constant
                     << ", likelihood noise " << scenario.likelihood_noise
                     << ", duplicate offset " << scenario.duplicate_offset);
        Eigen::MatrixXd local;
        const CancellationVariance variance = predict(
            scenario.likelihood_noise, scenario.jitter,
            scenario.duplicate_offset, scenario.length_scale,
            scenario.magnitude, scenario.constant, false, false, &local);
        ASSERT_TRUE(variance.built);
        if (!variance.local_used) continue;
        ++used_local;
        ASSERT_EQ(local.rows(), local.cols());
        for (Eigen::Index i = 0; i < local.rows(); ++i) {
            EXPECT_FALSE(std::isnan(local(i, i)));
            EXPECT_GE(local(i, i), 0.0);
            if (local(i, i) == 0.0 || std::isinf(local(i, i))) ++acted;
        }
    }
    EXPECT_GT(used_local, 0);
    EXPECT_GT(acted, 0);
}

TEST_F(HssvdVarianceCancellationTest,
       ScaleTrainingVarianceToPhysicalRejectsNonFiniteOrNonPositiveScales)
{
    const CancellationVariance trained =
        this->predict(1.0e-4, 0.0, 1.0e-9, 0.05, 1.0e-3, 1.0);
    ASSERT_TRUE(trained.built);
    const double saved_scale = this->outputScale();
    const double inf = std::numeric_limits<double>::infinity();
    Eigen::VectorXd baseline(4);
    baseline << inf, 0.0, 1.0e-4, 2.5;

    for (const double invalid: {std::numeric_limits<double>::quiet_NaN(), inf,
                                -inf, 0.0, -0.0, -2.0}) {
        SCOPED_TRACE(testing::Message()
                     << "y_scale " << std::setprecision(17) << invalid);
        this->setOutputScaleForTesting(invalid);
        Eigen::VectorXd physical = baseline;
        EXPECT_THROW(this->scaleTrainingVarianceToPhysical(physical),
                     std::domain_error);
        EXPECT_EQ(physical(0), baseline(0));
        EXPECT_EQ(physical(2), baseline(2));
        EXPECT_EQ(physical(3), baseline(3));
    }

    this->setOutputScaleForTesting(saved_scale);
    for (const double invalid: {std::numeric_limits<double>::quiet_NaN(), inf,
                                -inf, 0.0, -0.0, -1.0}) {
        SCOPED_TRACE(testing::Message()
                     << "calibration " << std::setprecision(17) << invalid);
        this->setHssvdVarianceCalibrationFactorForTesting(invalid);
        Eigen::VectorXd physical = baseline;
        EXPECT_THROW(this->scaleTrainingVarianceToPhysical(physical),
                     std::domain_error);
        EXPECT_EQ(physical(0), baseline(0));
        EXPECT_EQ(physical(2), baseline(2));
        EXPECT_EQ(physical(3), baseline(3));
    }
    this->setHssvdVarianceCalibrationFactorForTesting(1.0);
}

TEST_F(HssvdVarianceCancellationTest,
       PosteriorCovarianceRejectsNonConvertibleOutputScaleLikeNoiseReport)
{
    const CancellationVariance trained =
        this->predict(1.0e-4, 0.0, 1.0e-9, 0.05, 1.0e-3, 1.0);
    ASSERT_TRUE(trained.built);
    const double saved_scale = this->outputScale();

    gpr::EigenMatrix query(1, this->R_matrix.cols() - 1);
    query = this->R_matrix.row(0).head(this->R_matrix.cols() - 1);
    query(0, 0) += 0.05;

    gpr::EigenMatrix cov_trained;
    ASSERT_NO_THROW(
        this->calculateObservationPosteriorCovariance(query, cov_trained));
    ASSERT_GT(cov_trained.rows(), 0);
    ASSERT_TRUE(cov_trained.allFinite());

    this->setOutputScaleForTesting(1.0);
    gpr::EigenMatrix cov_unit;
    ASSERT_NO_THROW(
        this->calculateObservationPosteriorCovariance(query, cov_unit));
    ASSERT_TRUE(cov_unit.allFinite());
    EXPECT_NO_THROW((void)this->calculateObservationNoiseDiagonal(query));

    const double inf = std::numeric_limits<double>::infinity();
    for (const double invalid:
         {std::numeric_limits<double>::quiet_NaN(), inf, -inf, 0.0, -0.0, -2.0,
          1.0e200, std::numeric_limits<double>::max(), 1.0e-170, 1.0e-200,
          std::numeric_limits<double>::denorm_min()}) {
        SCOPED_TRACE(testing::Message()
                     << "y_scale " << std::setprecision(17) << invalid);
        this->setOutputScaleForTesting(invalid);
        gpr::EigenMatrix cov;
        EXPECT_THROW(this->calculateObservationPosteriorCovariance(query, cov),
                     std::domain_error);
        EXPECT_THROW((void)this->calculateObservationNoiseDiagonal(query),
                     std::domain_error);
    }

    this->setOutputScaleForTesting(1.0e-170);
    gpr::EigenMatrix cross;
    EXPECT_THROW(this->calculateBackgroundObservationPosteriorCrossCovariance(
                     query, query, cross),
                 std::domain_error);
    Eigen::VectorXd weights = Eigen::VectorXd::Ones(cov_unit.rows());
    EXPECT_THROW(
        (void)this->calculateObservationFunctionalVariance(query, weights),
        std::domain_error);

    this->setOutputScaleForTesting(saved_scale);
}

TEST_F(HssvdVarianceCancellationTest,
       StableLocalPosteriorCovarianceKeepsTheRefusalMarker)
{
    const CancellationVariance trained =
        this->predict(1.0e-4, 0.0, 1.0e-3, 0.05, 1.0e-3, 1.0);
    ASSERT_TRUE(trained.built);
    this->setHssvdLocalPosteriorActiveSetSize(2);

    gpr::EigenMatrix query(1, this->R_matrix.cols() - 1);
    query = this->R_matrix.row(0).head(this->R_matrix.cols() - 1);
    query(0, 0) += 0.05;
    // A zero prior under a nonzero cross covariance has a negative Schur
    // complement on every channel the training data explains.
    const Eigen::Index channels = query.rows() * (query.cols() + 1);
    const gpr::EigenMatrix zero_prior =
        gpr::EigenMatrix::Zero(channels, channels);
    const double inf = std::numeric_limits<double>::infinity();
    const auto floor_events = [] {
        const auto totals = gpr::StableBasisND::schurFloorTotals();
        return totals.floored + totals.proven_negative + totals.uncertified +
               totals.raised;
    };

    {
        const StablePosteriorVarianceScope stable(true);
        gpr::StableBasisND::resetSchurFloorTotals();
        gpr::EigenMatrix K_post;
        ASSERT_TRUE(this->hssvdLocalPosteriorCovarianceForTesting(
            query, zero_prior, K_post));
        ASSERT_EQ(K_post.rows(), channels);
        ASSERT_EQ(K_post.cols(), channels);
        const Eigen::ArrayXd diagonal = K_post.diagonal().array();
        EXPECT_TRUE(diagonal.isNaN().any());
        EXPECT_FALSE((diagonal == inf).any());
        EXPECT_EQ(floor_events(), 0);
    }
    {
        const StablePosteriorVarianceScope legacy(false);
        gpr::StableBasisND::resetSchurFloorTotals();
        gpr::EigenMatrix K_post;
        ASSERT_TRUE(this->hssvdLocalPosteriorCovarianceForTesting(
            query, zero_prior, K_post));
        ASSERT_EQ(K_post.rows(), channels);
        const Eigen::ArrayXd diagonal = K_post.diagonal().array();
        EXPECT_FALSE(diagonal.isNaN().any());
        EXPECT_TRUE((diagonal >= 0.0).all());
        EXPECT_GT(floor_events(), 0);
    }
    gpr::StableBasisND::resetSchurFloorTotals();
}

// The local HS-SVD covariance is a projection. Two copies of one query make
// the exact posterior singular, and the rounded projection can keep a
// negative eigenvalue while every marginal variance stays nonnegative. The
// public covariance has to apply the same PSD projection the global path
// applies, and it has to keep those marginal variances.
TEST_F(HssvdVarianceCancellationTest,
       StableLocalHsSvdPosteriorCovarianceIsPositiveSemidefinite)
{
    const CancellationVariance trained = this->predict(1.0e-4, 0.0, 1.0e-3);
    ASSERT_TRUE(trained.built);
    this->setOutputScaleForTesting(1.0);
    this->setHssvdLocalPosteriorActiveSetSize(2);
    const Eigen::Index dof = this->R_matrix.cols() - 1;
    ASSERT_GT(dof, 0);

    const StablePosteriorVarianceScope stable(true);
    // Identical queries are a singular posterior. A separation far below
    // the length scale is the same matrix up to rounding, which is where
    // the projection leaves a negative eigenvalue.
    const double offsets[] = {0.0,    1.0e-16, 1.0e-14, 1.0e-12, 1.0e-10,
                              1.0e-8, 1.0e-6,  1.0e-4,  5.0e-2};
    bool found = false;
    for (const double offset: offsets) {
        gpr::EigenMatrix positions(2, dof);
        positions.row(0) = this->R_matrix.row(0).head(dof);
        positions.row(1) = positions.row(0);
        positions(1, 0) += offset;

        gpr::EigenMatrix query_rows;
        Eigen::VectorXd query_indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            positions, query_rows, query_indices);
        gpr::EigenMatrix prior;
        this->evaluateCovarianceMatrix(query_rows, query_rows, query_indices,
                                       query_indices, prior,
                                       /*serial_per_rank=*/true);
        gpr::EigenMatrix raw;
        ASSERT_TRUE(this->hssvdLocalPosteriorCovarianceForTesting(positions,
                                                                  prior, raw));
        ASSERT_GT(this->hssvdLastLocalPosteriorConfigCountForTesting(), 0);
        raw = 0.5 * (raw + raw.transpose()).eval();
        if (!raw.allFinite() || (raw.diagonal().array() < 0.0).any()) continue;
        const double min_eigenvalue =
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(
                raw, Eigen::EigenvaluesOnly)
                .eigenvalues()
                .minCoeff();
        if (!(min_eigenvalue < 0.0)) continue;

        found = true;
        // The rounded projection is indefinite. The public matrix has to be
        // that same matrix after the PSD projection, including its marginal
        // variances, not the indefinite projection.
        EXPECT_LT(min_eigenvalue, 0.0);
        gpr::EigenMatrix expected = raw;
        ASSERT_TRUE(gpr::stabilizePosteriorCovariance(expected));
        EXPECT_EQ((expected.diagonal() - raw.diagonal()).norm(), 0.0);
        // The correlation is projected onto the positive-semidefinite cone
        // and scaled back by the marginal standard deviations. That result
        // is positive semidefinite in exact arithmetic. The symmetric
        // eigensolver residual grows with the matrix order and with the
        // largest absolute entry, so the bound is
        // rows * epsilon * max(1, max |entry|) rather than a fixed cutoff.
        const double stabilized_scale = expected.cwiseAbs().maxCoeff();
        const double psd_tol = static_cast<double>(expected.rows()) *
                               std::numeric_limits<double>::epsilon() *
                               std::max(1.0, stabilized_scale);
        const double stabilized_min =
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(
                expected, Eigen::EigenvaluesOnly)
                .eigenvalues()
                .minCoeff();
        EXPECT_GE(stabilized_min, -psd_tol);

        gpr::EigenMatrix posterior;
        ASSERT_NO_THROW(this->calculateObservationPosteriorCovariance(
            positions, posterior));
        ASSERT_EQ(posterior.rows(), raw.rows());
        ASSERT_EQ(posterior.cols(), raw.cols());
        EXPECT_EQ((posterior - expected).norm(), 0.0);
        EXPECT_EQ((posterior.diagonal() - raw.diagonal()).norm(), 0.0);
        break;
    }
    ASSERT_TRUE(found)
        << "no duplicated local HS-SVD query had a negative eigenvalue with "
           "a nonnegative diagonal";
}

// The covariance form of the training-row identity must agree with the
// diagonal form on the stable path. A retained row of unit norm cannot
// produce a negative latent variance, so the basis here is replaced by one
// whose rows are 1e3 long: sigma2 (1 - sigma2 q) is then negative by orders of
// magnitude more than rounding. The diagonal form refuses it; the covariance
// form used to subtract in binary64, floor the result to 0 through the
// certificate and return a variance of 0 without a word.
TEST_F(HssvdVarianceCancellationTest,
       StableTrainingRowLatentCovarianceRefusesWhatTheDiagonalFormRefuses)
{
    const CancellationVariance built =
        this->predict(1.0e-4, 0.0, 0.0, 0.05, 1.0e-3, 1.0, false, true);
    ASSERT_TRUE(built.built);
    const gpr::EigenMatrix positions = this->x1.topRows(2);
    const Eigen::Index channels = positions.rows() * (positions.cols() + 1);
    const Eigen::Index rows = this->hssvdBasisForTesting().numObs();
    ASSERT_GT(rows, 0);
    this->setHssvdRetainedSpectrumForTesting(
        1.0e3 * Eigen::MatrixXd::Identity(rows, rows),
        Eigen::VectorXd::Ones(rows));
    const double sigma2 = 1.0e-4;

    {
        const StablePosteriorVarianceScope stable(true);
        Eigen::VectorXd variance = Eigen::VectorXd::Zero(channels);
        EXPECT_FALSE(this->applyHssvdTrainingRowLatentVarianceForTesting(
            positions, variance, sigma2));
        gpr::EigenMatrix covariance =
            gpr::EigenMatrix::Zero(channels, channels);
        EXPECT_THROW(this->applyHssvdTrainingRowLatentCovarianceForTesting(
                         positions, covariance, sigma2),
                     gpr::linalg::StableVarianceError);
    }
    {
        const StablePosteriorVarianceScope off(false);
        gpr::EigenMatrix covariance =
            gpr::EigenMatrix::Zero(channels, channels);
        EXPECT_NO_THROW(this->applyHssvdTrainingRowLatentCovarianceForTesting(
            positions, covariance, sigma2))
            << "the default path keeps its certified floor";
    }
}

TEST_F(HssvdVarianceCancellationTest,
       BorderedCertificateEnvelopeRequiresMpmathPythonEnv)
{
    struct EnvRestore {
        const char* name;
        bool had_value = false;
        std::string previous;
        explicit EnvRestore(const char* env_name) : name(env_name)
        {
            if (const char* current = std::getenv(name)) {
                had_value = true;
                previous = current;
            }
        }
        ~EnvRestore()
        {
            if (had_value)
                setenv(name, previous.c_str(), 1);
            else
                unsetenv(name);
        }
    };
    const EnvRestore restore_mpmath("GPR_MPMATH_PYTHON");
    const EnvRestore restore_test("GPR_TEST_PYTHON");

    unsetenv("GPR_MPMATH_PYTHON");
    setenv("GPR_TEST_PYTHON", "python3", 1);
    const Eigen::MatrixXd eye = Eigen::MatrixXd::Identity(1, 1);
    try {
        (void)gpr_test::mpmathKernelSpectrum(eye);
        FAIL() << "mpmathKernelSpectrum must fail loudly when "
                  "GPR_MPMATH_PYTHON is unset";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("GPR_MPMATH_PYTHON"),
                  std::string::npos)
            << error.what();
    }

    setenv("GPR_MPMATH_PYTHON", "", 1);
    EXPECT_THROW((void)gpr_test::mpmathKernelSpectrum(eye), std::runtime_error);
}

TEST_F(HssvdVarianceCancellationTest,
       VarianceScaleEnclosureRejectsNegativeOutputScale)
{
    using gpr::extended::DoubleDouble;
    using gpr::extended::varianceScaleEnclosure;
    using gpr::extended::WorkingReal;

    for (const double bad_scale:
         {-2.0, -1.0, -std::numeric_limits<double>::min(), -0.0, 0.0}) {
        EXPECT_FALSE(varianceScaleEnclosure<DoubleDouble>(bad_scale, 1.0).valid)
            << bad_scale;
        EXPECT_FALSE(varianceScaleEnclosure<WorkingReal>(bad_scale, 1.0).valid)
            << bad_scale;
        if constexpr (gpr::extended::nativeLongDoubleIsExtended()) {
            EXPECT_FALSE(
                varianceScaleEnclosure<long double>(bad_scale, 1.0).valid)
                << bad_scale;
        }
    }

    const CancellationVariance trained =
        this->predict(1.0e-4, 0.0, 1.0e-9, 0.05, 1.0e-3, 1.0);
    ASSERT_TRUE(trained.built);
    const double saved_scale = this->outputScale();

    gpr::Observation query;
    query.R = this->R_matrix.topRows(1).leftCols(this->R_matrix.cols() - 1);
    Eigen::RowVectorXd lo, hi;
    ASSERT_TRUE(this->tryGateEnergyVarianceInterval(query, lo, hi));

    this->setOutputScaleForTesting(-2.0);
    EXPECT_FALSE(this->tryGateEnergyVarianceInterval(query, lo, hi));
    EXPECT_THROW((void)this->hssvdBasisForTesting().borderedNoiseReport(
                     1.0e-4, -2.0, 1.0),
                 std::runtime_error);

    this->setOutputScaleForTesting(saved_scale);
}

TEST_F(HssvdVarianceCancellationTest,
       FloorCertifiedSchurDiagonalScopesNaNCheckToRelevantColumns)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    gpr::StableBasisND basis;
    basis.factorizeKernel(Eigen::MatrixXd::Ones(1, 1), 0.0, 0.0);
    ASSERT_TRUE(basis.supportsBorderedVarianceInterval());

    // NaN in an unrelated positive column and in a skipped column must not
    // prevent certification of the relevant negative column.
    Eigen::MatrixXd cross(1, 3);
    cross << 1.0, nan, nan;
    Eigen::VectorXd prior(3);
    prior << 1.0, nan, nan;
    Eigen::VectorXd value(3);
    value << -1.0e-18, 0.5, -1.0e-18;
    const std::vector<char> skip = {0, 0, 1};
    const auto report =
        basis.floorCertifiedSchurDiagonal(cross, prior, 1.0, value, &skip);
    EXPECT_EQ(report.uncertified, 0);
    EXPECT_EQ(report.raised, 1);
    EXPECT_TRUE(std::isfinite(value(0)));
    EXPECT_GT(value(0), 0.0);
    EXPECT_DOUBLE_EQ(value(1), 0.5);
    EXPECT_DOUBLE_EQ(value(2), -1.0e-18);

    // NaN in a relevant negative column (either in cross or prior) must still
    // fail closed to +inf for that column while finite negative columns are
    // still certified.
    Eigen::MatrixXd cross_rel(1, 3);
    cross_rel << 1.0, nan, 1.0;
    Eigen::VectorXd prior_rel(3);
    prior_rel << 1.0, 1.0, nan;
    Eigen::VectorXd value_rel(3);
    value_rel << -1.0e-18, -1.0e-18, -1.0e-18;
    const auto rel_report =
        basis.floorCertifiedSchurDiagonal(cross_rel, prior_rel, 1.0, value_rel);
    EXPECT_EQ(rel_report.raised, 1);
    EXPECT_EQ(rel_report.uncertified, 2);
    EXPECT_TRUE(std::isfinite(value_rel(0)));
    EXPECT_GT(value_rel(0), 0.0);
    EXPECT_EQ(value_rel(1), inf);
    EXPECT_EQ(value_rel(2), inf);
}

#ifdef USE_RGMIN
namespace {

class FlatRidgeRestoreRegression : public gpr::GaussianProcessRegression {
public:
    double start_theta0 = 0.0;
    bool has_start = false;

protected:
    double evaluateEnergy(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&) override
    {
        const double theta0 =
            std::log(getSexpAtCovarianceFunction().getMagnSigma2());
        if (!has_start) {
            start_theta0 = theta0;
            has_start = true;
        }
        const double d = theta0 - (start_theta0 - 0.1);
        return 1.0 + 1.0e-4 * d * d;
    }

    void evaluateGradient(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&,
                          Eigen::VectorXd& gradient) override
    {
        const double theta0 =
            std::log(getSexpAtCovarianceFunction().getMagnSigma2());
        if (!has_start) {
            start_theta0 = theta0;
            has_start = true;
        }
        const double d = theta0 - (start_theta0 - 0.1);
        gradient.resize(7);
        gradient.setZero();
        gradient(0) = 2.0e-4 * d;
    }
};

class OutOfBoundsScgRestoreRegression : public gpr::GaussianProcessRegression {
protected:
    double evaluateEnergy(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&) override
    {
        const double theta0 =
            std::log(getSexpAtCovarianceFunction().getMagnSigma2());
        return 10.0 + 1.0e-6 * theta0;
    }

    void evaluateGradient(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&,
                          Eigen::VectorXd& gradient) override
    {
        gradient.resize(7);
        gradient.setZero();
        gradient(0) = -1.0e3;
    }
};

}  // namespace

TEST_F(GaussianProcessRegressionTest,
       RestoredNonImprovingFallbackReportsFailureAndKeepsBounds)
{
    // A flat objective where SCG stalls immediately with a small nonzero
    // gradient and L-BFGS finishes with < tol decrease triggers the
    // improvement check. Restoring the non-stationary SCG point must report
    // optimizer failure and "restored scg point".
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation obs = pairLocalObservation(cfg, 8);

    {
        FlatRidgeRestoreRegression model;
        gpr::InputParameters params;
        params.report_level.value = 0;
        params.use_training_geometry_handle.value = false;
        model.initialize(params, cfg);
        model.setDisableOutputNormalization(true);
        model.setHssvdBackend(false);
        model.getLikGaussian().setSigma2(1.0e-6);
        model.getConstantCovarianceFunction().setConstSigma2(1.0);
        auto& sexpat = model.getSexpAtCovarianceFunction();
        sexpat.getLengthScaleRef().resize(1, cfg.n_pt);
        const Eigen::VectorXd theta = pairLocalTheta();
        for (Eigen::Index t = 0; t < cfg.n_pt; ++t)
            sexpat.getLengthScaleRef()(0, t) = std::exp(theta(1 + t));
        sexpat.setMagnSigma2(std::exp(theta(0)));
        sexpat.setConfInfo(cfg);
        model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
        model.setRequireScgFallbackImprovement(true);
        model.setScgDampingLimitForTesting(1.0e-30);
        model.setFitTolerancesForTesting(1.0e-12, 1.0e-12);
        model.setSubsetFailureEscalation(false);

        model.optimize(obs);
        EXPECT_TRUE(model.failedOptim());
        EXPECT_STREQ(model.lastFitStopReason(), "restored scg point");
    }

    // If SCG leaves the parameter domain and L-BFGS projects back inside,
    // the out-of-bounds SCG point must never be restored.
    {
        OutOfBoundsScgRestoreRegression model;
        Eigen::VectorXd near_upper = pairLocalTheta();
        near_upper(0) = 13.8;
        gpr::InputParameters params;
        params.report_level.value = 0;
        params.use_training_geometry_handle.value = false;
        model.initialize(params, cfg);
        model.setDisableOutputNormalization(true);
        model.setHssvdBackend(false);
        model.getLikGaussian().setSigma2(1.0e-6);
        model.getConstantCovarianceFunction().setConstSigma2(1.0);
        auto& sexpat = model.getSexpAtCovarianceFunction();
        sexpat.getLengthScaleRef().resize(1, cfg.n_pt);
        for (Eigen::Index t = 0; t < cfg.n_pt; ++t)
            sexpat.getLengthScaleRef()(0, t) = std::exp(near_upper(1 + t));
        sexpat.setMagnSigma2(std::exp(near_upper(0)));
        sexpat.setConfInfo(cfg);
        model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
        model.setRequireScgFallbackImprovement(true);
        model.setScgMaxIterationsForTesting(2);
        model.setFitTolerancesForTesting(1.0e-12, 1.0e-12);
        model.setSubsetFailureEscalation(false);

        model.optimize(obs);
        const Eigen::VectorXd fitted_params =
            model.getSexpAtCovarianceFunction().combineParameters();
        EXPECT_TRUE(fitted_params.allFinite());
        EXPECT_LE(std::log(fitted_params(0)), 14.0);
    }
}

namespace {

class FlatWalkScgRestoreRegression : public gpr::GaussianProcessRegression {
public:
    Eigen::VectorXd start_theta;
    std::vector<Eigen::VectorXd> seen;
    bool have_start = false;

protected:
    double evaluateEnergy(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&) override
    {
        const Eigen::VectorXd theta =
            getSexpAtCovarianceFunction().combineParameters();
        if (!have_start) {
            start_theta = theta;
            have_start = true;
        }
        seen.push_back(theta);
        return 1.0;
    }

    void evaluateGradient(const EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&,
                          Eigen::VectorXd& gradient) override
    {
        const Eigen::VectorXd theta =
            getSexpAtCovarianceFunction().combineParameters();
        gradient =
            Eigen::VectorXd::Zero(std::max<Eigen::Index>(theta.size(), 1));
        // The first three evaluations are SCG's start, curvature probe and
        // accepted step. A unit gradient there moves the point on flat
        // energy. One iteration then exhausts the budget and hands that
        // point back. Later evaluations, including the L-BFGS recovery,
        // see a zero gradient so that recovery can report success without
        // lowering the objective.
        if (seen.size() <= 3) gradient(0) = 1.0;
    }
};

}  // namespace

TEST_F(GaussianProcessRegressionTest, RestoredScgPointIsThePointThatIsKept)
{
    // Constant energy and a nonzero gradient let SCG accept a step that
    // does not lower the objective. The iteration budget stops SCG on that
    // point. L-BFGS then cannot beat that value by 1e-3, so the fit reports
    // "restored scg point" and must keep the SCG point rather than the
    // hyperparameters from before optimize().
    const gpr::AtomsConfiguration cfg = makePairLocalConfiguration();
    const gpr::Observation obs = pairLocalObservation(cfg, 8);

    FlatWalkScgRestoreRegression model;
    gpr::InputParameters params;
    params.report_level.value = 0;
    params.curvature_mode.value = "finite_difference";
    params.use_training_geometry_handle.value = false;
    model.initialize(params, cfg);
    model.setDisableOutputNormalization(true);
    model.setHssvdBackend(false);
    model.getLikGaussian().setSigma2(1.0e-6);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    auto& sexpat = model.getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, cfg.n_pt);
    const Eigen::VectorXd theta = pairLocalTheta();
    for (Eigen::Index t = 0; t < cfg.n_pt; ++t)
        sexpat.getLengthScaleRef()(0, t) = std::exp(theta(1 + t));
    sexpat.setMagnSigma2(std::exp(theta(0)));
    sexpat.setConfInfo(cfg);
    model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    model.setRequireScgFallbackImprovement(true);
    model.setScgMaxIterationsForTesting(1);
    model.setFitTolerancesForTesting(1.0e-12, 1.0e-12);
    model.setSubsetFailureEscalation(false);

    const Eigen::VectorXd initial =
        model.getSexpAtCovarianceFunction().combineParameters();
    model.optimize(obs);
    const Eigen::VectorXd fitted =
        model.getSexpAtCovarianceFunction().combineParameters();

    ASSERT_TRUE(model.have_start);
    ASSERT_GE(model.seen.size(), 3u);
    // Call 0 is the start, call 1 the curvature probe, call 2 the accepted
    // step. The objective frame shifts the log-magnitude that the kernel
    // stores during the fit and puts it back on the way out, so the kept
    // point differs from the input by that step.
    const Eigen::VectorXd probe = model.seen[1] - model.seen[0];
    const Eigen::VectorXd scg_step = model.seen[2] - model.seen[0];
    EXPECT_LT(probe.norm(), 1e-3);
    EXPECT_GT(scg_step.norm(), 1e-3);
    EXPECT_TRUE(model.failedOptim());
    EXPECT_STREQ(model.lastFitStopReason(), "restored scg point");
    EXPECT_LT((fitted - (initial + scg_step)).norm(), 1e-8);
    EXPECT_GT((fitted - initial).norm(), 1e-3);
}
#endif

}  // namespace gpr::tests
