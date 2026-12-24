// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Hyperparameter optimisation entrypoints (SCG warm-start, monitor /
// adapt history, full-data refit, ARD-disabled factorized path) plus
// the configuration update hook. All methods stay on
// GaussianProcessRegression; their definitions move into this TU so the
// monolithic .cpp can keep shrinking.

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <unordered_set>
#include <utility>

#include "../../../backend/DistributionFunctions.h"
#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../auxiliary/ForceNorm.h"
#include "../../auxiliary/InverseDistanceDescriptor.h"
#include "../../linalg/TeamFactor.h"
#include "../../numerics/DecisionBand.h"
#include "../PhaseTimers.h"
#include "Helpers.h"
#include "KernelGeometryIdentity.h"
#include "gpr/prior/CovalentBondPrior.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/DistributedState.h"
#endif
#include "../AnnealStage.h"
#include "../FactorizedLikelihood.h"
#include "../GaussianProcessRegression.h"
#ifdef GPR_LINALG_KOKKOS
#include "../../linalg/KokkosMolecularPosterior.h"
#endif
#include "../JointObservation.h"
#include "../NoiseGridSearch.h"
#include "LaplacePosteriorTypes.h"
#include "OptimizerState.h"
#include "QuadraticEvidence.h"
#include "ScalapackState.h"
#include "TiedLengthScaleObjective.h"

namespace {
template <typename T>
inline constexpr bool kUsesScg = std::is_same_v<T, funcmin::RgminScg>;
// Rgmin SCG and rgmin L-BFGS share the MAP settings and the
// exhausted-budget flag. A single trait keeps the call sites from
// drifting as alternatives are added to the variant.
template <typename T>
inline constexpr bool kIsScgLike = std::is_same_v<T, funcmin::RgminScg> ||
                                   std::is_same_v<T, funcmin::RgminOpt>;
}  // namespace

namespace gpr {
namespace {

std::vector<bool> fullRefitMask(const SexpatCF* kernel,
                                const LikGaussian* likelihood)
{
    if (kernel == nullptr) return {};
    return std::vector<bool>(
        1 + kernel->getLengthScaleRef().size() +
            (likelihood != nullptr && likelihood->getOptimizeSigma2()),
        true);
}

// Profile C = sf2 * (Kt + rho * I). Kt is the sexpat kernel at unit signal
// variance, without the constant kernel and without observation noise.
// FactorizedLikelihood adds rho to the eigenvalues of Kt and returns sf2.
// The observation noise of that covariance is sf2 * rho, in training units.
// scripts/derive_chem_factorized_hyper.py pins the closed form.
struct ProfiledKernelScale {
    double signal = 0.0;
    double noise = 0.0;
    double nlml = std::numeric_limits<double>::infinity();
    bool ok = false;
};

ProfiledKernelScale profileUnitKernelScale(GaussianProcessRegression& model,
                                           const EigenMatrix& rows,
                                           const Eigen::VectorXd& indices,
                                           const Eigen::VectorXd& targets)
{
    ProfiledKernelScale scale;
    if (model.sexpat_cov_func == nullptr || rows.rows() != targets.size() ||
        rows.rows() == 0 || !targets.allFinite())
        return scale;
    const double saved_signal = model.sexpat_cov_func->getMagnSigma2();
    model.sexpat_cov_func->setMagnSigma2(1.0);
    struct RestoreSignal {
        SexpatCF* kernel;
        double saved;
        bool armed = true;
        ~RestoreSignal()
        {
            if (armed && kernel != nullptr) kernel->setMagnSigma2(saved);
        }
    } restore{model.sexpat_cov_func.get(), saved_signal};

    EigenMatrix kernel;
    model.evaluateTrainingCovarianceMatrix(rows, indices, kernel, false, false,
                                           false);
    if (kernel.rows() != targets.size() || kernel.cols() != targets.size() ||
        !kernel.allFinite())
        return scale;
    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(kernel);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite() ||
        !solver.eigenvectors().allFinite())
        return scale;
    FactorizedLikelihood likelihood;
    likelihood.setEigendecomposition(solver.eigenvalues(),
                                     solver.eigenvectors(), targets);
    const NoiseSearchResult result = NoiseGridSearch().searchGP(likelihood);
    const double signal = result.best_prefactor;
    const double noise = signal * result.best_noise;
    if (!std::isfinite(result.best_likelihood) || !(signal > 0.0) ||
        !std::isfinite(noise) || !(noise > 0.0))
        return scale;
    scale.signal = signal;
    scale.noise = noise;
    scale.nlml = result.best_likelihood;
    scale.ok = true;
    return scale;
}

// A pair type's length scale is resolved by the fit rows when their
// inverse-distance features of that type span at least one length scale,
// where the kernel has fallen by 1/e. Rows that span less see only the
// quadratic part of the kernel, so the marginal likelihood does not
// identify the length scale and the MAP point is set by the priors.
std::vector<bool> lengthScalesResolvedByRows(const SexpatCF& kernel,
                                             const Coord& rows)
{
    const auto& length_scales = kernel.getLengthScaleRef();
    const Eigen::Index count = length_scales.size();
    std::vector<bool> resolved(static_cast<std::size_t>(count), false);
    const auto& configuration = kernel.getConfInfo();
    const double far_radius = kernel.farFieldRadius();
    const std::vector<int> pair_types =
        InverseDistanceDescriptor::featurePairtypes(configuration, far_radius);
    Eigen::VectorXd low, high, features;
    for (Eigen::Index row = 0; row < rows.rows(); ++row) {
        const Coord position = rows.row(row);
        InverseDistanceDescriptor::compute(position, configuration, features,
                                           far_radius);
        if (features.size() != static_cast<Eigen::Index>(pair_types.size()) ||
            !features.allFinite())
            return std::vector<bool>(static_cast<std::size_t>(count), true);
        if (row == 0) {
            low = features;
            high = features;
        } else {
            low = low.cwiseMin(features);
            high = high.cwiseMax(features);
        }
    }
    if (rows.rows() < 2) return resolved;
    for (std::size_t feature = 0; feature < pair_types.size(); ++feature) {
        const int type = pair_types[feature];
        if (type < 0 || type >= count) continue;
        const auto f = static_cast<Eigen::Index>(feature);
        if (high(f) - low(f) >= *(length_scales.data() + type))
            resolved[static_cast<std::size_t>(type)] = true;
    }
    return resolved;
}

struct TrainingGeometryObjective {
    GaussianProcessRegression& gp;
    const TrainingKernelGeometry& geometry;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y,
                                   EnergyAndGradient& energy_and_gradient)
    {
        if (gp.getHyperparameterObjectiveMode() ==
            HyperparameterObjectiveMode::LOO) {
            gp.evaluateLeaveOneOutEnergyAndGradientFromGeometry(
                w, geometry, x, x_ind, y, energy_and_gradient);
            return;
        }
        if (gp.getHyperparameterObjectiveMode() ==
            HyperparameterObjectiveMode::LOCAL_LOO) {
            gp.evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
                w, geometry, x, x_ind, y, energy_and_gradient);
            return;
        }
        gp.evaluateEnergyAndGradientFromGeometry(w, geometry, x, x_ind, y,
                                                 energy_and_gradient);
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const EigenMatrix& x,
                          const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y)
    {
        if (gp.getHyperparameterObjectiveMode() ==
            HyperparameterObjectiveMode::LOO) {
            double energy = 0.0;
            Eigen::VectorXd gradient;
            EnergyAndGradient energy_and_gradient(energy, gradient);
            gp.evaluateLeaveOneOutEnergyAndGradientFromGeometry(
                w, geometry, x, x_ind, y, energy_and_gradient);
            return energy_and_gradient.energy;
        }
        if (gp.getHyperparameterObjectiveMode() ==
            HyperparameterObjectiveMode::LOCAL_LOO) {
            return gp.evaluateLocalNeighborhoodLooEnergy(w, x, x_ind, y);
        }
        return gp.evaluateEnergyFromGeometry(w, geometry, x, x_ind, y);
    }

    bool evaluateGradientAfterEnergy(const Eigen::VectorXd& w,
                                     const EigenMatrix& x,
                                     const Eigen::VectorXd& x_ind,
                                     const Eigen::VectorXd& y,
                                     Eigen::VectorXd& gradient)
    {
        if (gp.getHyperparameterObjectiveMode() ==
                HyperparameterObjectiveMode::LOO ||
            gp.getHyperparameterObjectiveMode() ==
                HyperparameterObjectiveMode::LOCAL_LOO) {
            return false;
        }
        return gp.evaluateGradientAfterEnergyFromGeometry(w, geometry, x, x_ind,
                                                          y, gradient);
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd& x_ind,
                                      const EigenMatrix& x,
                                      const Eigen::VectorXd& y,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        return gp.evaluateDirectionalCurvature(x_ind, x, y, direction,
                                               curvature, &geometry);
    }

    [[nodiscard]] bool exactNlmlHessianVectorAvailable() const
    {
        return gp.exactNlmlHessianVectorAvailable();
    }

    bool evaluateNlmlHessianVector(const Eigen::VectorXd& x_ind,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& y,
                                   const Eigen::VectorXd& direction,
                                   Eigen::VectorXd& product)
    {
        return gp.evaluateNlmlHessianVector(x_ind, x, y, direction, product,
                                            &geometry);
    }
};

#ifdef GPR_LINALG_SCALAPACK
struct CanonicalDistributedMapObjective {
    GaussianProcessRegression& gp;
    const TrainingKernelGeometry& geometry;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y,
                                   EnergyAndGradient& energy_and_gradient)
    {
        const auto process_group = gp.mpiContext();

        double energy = std::numeric_limits<double>::quiet_NaN();
        Eigen::VectorXd gradient(w.size());
        EnergyAndGradient local(energy, gradient);
        if (gp.getHyperparameterObjectiveMode() ==
            HyperparameterObjectiveMode::LOO) {
            gp.evaluateLeaveOneOutEnergyAndGradientFromGeometry(
                w, geometry, x, x_ind, y, local);
        } else if (gp.getHyperparameterObjectiveMode() ==
                   HyperparameterObjectiveMode::LOCAL_LOO) {
            // Already an MPI collective internally (round-robin geometry
            // partition + ordered_sum_bcast), so every rank already holds
            // the identical energy/gradient here; the Bcast below is a
            // harmless no-op that keeps this branch uniform with the
            // other two objectives.
            gp.evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
                w, geometry, x, x_ind, y, local);
        } else {
            gp.evaluateEnergyAndGradientFromGeometry(w, geometry, x, x_ind, y,
                                                     local);
        }
        energy = local.energy;
        if (local.gradient.size() == w.size()) {
            gradient = local.gradient;
        } else {
            gradient.setZero();
        }

        MPI_Bcast(&energy, 1, MPI_DOUBLE, 0, process_group.comm);
        MPI_Bcast(gradient.data(), static_cast<int>(gradient.size()),
                  MPI_DOUBLE, 0, process_group.comm);
        energy_and_gradient.energy = energy;
        energy_and_gradient.gradient = gradient;
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const EigenMatrix& x,
                          const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y)
    {
        const auto process_group = gp.mpiContext();

        double energy = 0.0;
        if (gp.getHyperparameterObjectiveMode() ==
            HyperparameterObjectiveMode::LOO) {
            Eigen::VectorXd gradient;
            EnergyAndGradient local(energy, gradient);
            gp.evaluateLeaveOneOutEnergyAndGradientFromGeometry(
                w, geometry, x, x_ind, y, local);
            energy = local.energy;
        } else if (gp.getHyperparameterObjectiveMode() ==
                   HyperparameterObjectiveMode::LOCAL_LOO) {
            energy = gp.evaluateLocalNeighborhoodLooEnergy(w, x, x_ind, y);
        } else {
            energy = gp.evaluateEnergyFromGeometry(w, geometry, x, x_ind, y);
        }
        MPI_Bcast(&energy, 1, MPI_DOUBLE, 0, process_group.comm);
        return energy;
    }

    bool evaluateGradientAfterEnergy(const Eigen::VectorXd& w,
                                     const EigenMatrix& x,
                                     const Eigen::VectorXd& x_ind,
                                     const Eigen::VectorXd& y,
                                     Eigen::VectorXd& gradient)
    {
        if (gp.getHyperparameterObjectiveMode() ==
                HyperparameterObjectiveMode::LOO ||
            gp.getHyperparameterObjectiveMode() ==
                HyperparameterObjectiveMode::LOCAL_LOO) {
            return false;
        }

        const auto process_group = gp.mpiContext();
        bool ok = gp.evaluateGradientAfterEnergyFromGeometry(
            w, geometry, x, x_ind, y, gradient);
        int ok_int = ok ? 1 : 0;
        if (!ok || gradient.size() != w.size()) {
            gradient = Eigen::VectorXd::Zero(w.size());
        }
        MPI_Bcast(&ok_int, 1, MPI_INT, 0, process_group.comm);
        MPI_Bcast(gradient.data(), static_cast<int>(gradient.size()),
                  MPI_DOUBLE, 0, process_group.comm);
        return ok_int != 0 && gradient.allFinite();
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd& x_ind,
                                      const EigenMatrix& x,
                                      const Eigen::VectorXd& y,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        const auto process_group = gp.mpiContext();
        bool ok = gp.evaluateDirectionalCurvature(x_ind, x, y, direction,
                                                  curvature, &geometry);
        int ok_int = ok ? 1 : 0;
        if (!ok) {
            curvature = std::numeric_limits<double>::quiet_NaN();
        }
        MPI_Bcast(&ok_int, 1, MPI_INT, 0, process_group.comm);
        MPI_Bcast(&curvature, 1, MPI_DOUBLE, 0, process_group.comm);
        return ok_int != 0 && std::isfinite(curvature);
    }

    [[nodiscard]] bool exactNlmlHessianVectorAvailable() const
    {
        return gp.exactNlmlHessianVectorAvailable();
    }

    bool evaluateNlmlHessianVector(const Eigen::VectorXd& x_ind,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& y,
                                   const Eigen::VectorXd& direction,
                                   Eigen::VectorXd& product)
    {
        const auto process_group = gp.mpiContext();
        bool ok = gp.evaluateNlmlHessianVector(x_ind, x, y, direction, product,
                                               &geometry);
        int ok_int = ok ? 1 : 0;
        if (!ok || product.size() != direction.size()) {
            product = Eigen::VectorXd::Zero(direction.size());
        }
        MPI_Bcast(&ok_int, 1, MPI_INT, 0, process_group.comm);
        MPI_Bcast(product.data(), static_cast<int>(product.size()), MPI_DOUBLE,
                  0, process_group.comm);
        return ok_int != 0 && product.allFinite();
    }
};
#endif

}  // namespace

bool GaussianProcessRegression::canUseTrainingGeometryObjective() const noexcept
{
    return typeid(*this) == typeid(GaussianProcessRegression);
}

namespace {

bool sameMatrix(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a.array() == b.array()).all();
}

bool sameAtomicEnvironmentGeometry(const AtomsConfiguration& left,
                                   const AtomsConfiguration& right)
{
    const auto equal = [](const auto& a, const auto& b) {
        return a.rows() == b.rows() && a.cols() == b.cols() &&
               (a.size() == 0 ||
                std::equal(a.data(), a.data() + a.size(), b.data()));
    };
    if (!equal(left.atomicNrs, right.atomicNrs) ||
        !equal(left.is_frozen, right.is_frozen))
        return false;
    if (left.is_frozen.size() == 0) return true;
    if (left.positions.size() != right.positions.size() ||
        left.positions.size() != 3 * left.is_frozen.size())
        return false;
    for (Eigen::Index atom = 0; atom < left.is_frozen.size(); ++atom) {
        if (left.is_frozen.data()[atom] == MOVING_ATOM) continue;
        for (Eigen::Index axis = 0; axis < 3; ++axis)
            if (left.positions.data()[3 * atom + axis] !=
                right.positions.data()[3 * atom + axis])
                return false;
    }
    return true;
}

// An empty mask and an all-true mask describe the same fitted tangent space.
std::vector<bool> canonicalMask(std::vector<bool> mask)
{
    if (std::all_of(mask.begin(), mask.end(), [](bool on) { return on; }))
        mask.clear();
    return mask;
}

bool sameSettings(const ScgOptimizationSettings& a,
                  const ScgOptimizationSettings& b)
{
    return a.common.check_derivative == b.common.check_derivative &&
           a.common.max_iter == b.common.max_iter &&
           a.common.tolerance_func == b.common.tolerance_func &&
           a.common.tolerance_sol == b.common.tolerance_sol &&
           a.lambda_limit == b.lambda_limit && a.lambda == b.lambda &&
           a.use_tail_lower_barrier == b.use_tail_lower_barrier &&
           a.tail_lower_barrier == b.tail_lower_barrier &&
           a.curvature_mode == b.curvature_mode &&
           a.model_profile == b.model_profile &&
           a.map_prior_weight_mode == b.map_prior_weight_mode &&
           a.map_use_configured_magn_prior == b.map_use_configured_magn_prior &&
           a.map_use_lognormal_magn_prior == b.map_use_lognormal_magn_prior &&
           a.map_magn_prior_mu == b.map_magn_prior_mu &&
           a.map_magn_prior_s2 == b.map_magn_prior_s2 &&
           a.map_magn_prior_nu == b.map_magn_prior_nu &&
           a.map_use_configured_lengthscale_prior ==
               b.map_use_configured_lengthscale_prior &&
           a.map_lengthscale_prior_mu == b.map_lengthscale_prior_mu &&
           a.map_lengthscale_prior_s2 == b.map_lengthscale_prior_s2 &&
           a.map_lengthscale_prior_nu == b.map_lengthscale_prior_nu &&
           a.stationarity_step_stop == b.stationarity_step_stop &&
           canonicalMask(a.active_parameters) ==
               canonicalMask(b.active_parameters);
}

template <typename Fit>
bool samePriors(const Fit& last, SexpatCF& kernel)
{
    const PriorBase gaussian = kernel.getPriorParametersGaussian();
    const PriorBase sqrtt = kernel.getPriorParametersSqrtt();
    return last.prior_gaussian[0] == gaussian.getMu() &&
           last.prior_gaussian[1] == gaussian.getS2() &&
           last.prior_gaussian[2] == gaussian.getNu() &&
           last.prior_sqrtt[0] == sqrtt.getMu() &&
           last.prior_sqrtt[1] == sqrtt.getS2() &&
           last.prior_sqrtt[2] == sqrtt.getNu();
}

}  // namespace

bool GaussianProcessRegression::subsetFitUnchanged(
    const Observation& fit_observation) const
{
    const ConvergedSubsetFit& last = converged_subset_fit_;
    if (!skip_unchanged_subset_fit_ || !last.valid || !sexpat_cov_func ||
        !lik_gaussian)
        return false;
    // Bitwise equality of the rows, the theta, the likelihood noise and the
    // configuration that define the objective and its start.
    return last.optimization_mode == hyperparameter_optimization_mode_ &&
           last.objective_mode == hyperparameter_objective_mode_ &&
           last.lengthscale_floor == lengthscale_floor_ &&
           last.kappa_max == kappa_max_ &&
           last.principled_nugget == principled_nugget_ &&
           last.entry_mask ==
               canonicalMask(scg_opt_settings.active_parameters) &&
           sameSettings(last.settings, scg_opt_settings) &&
           last.optimize_sigma2 == lik_gaussian->getOptimizeSigma2() &&
           last.constant_sigma2 ==
               (const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0) &&
           last.jitter_sigma2 == jitter_sigma2 &&
           last.model_profile == model_profile_ &&
           last.hssvd_backend == use_hssvd_backend_ &&
           detail::sameSexpatGeometry(last.atoms_config, atoms_config) &&
           detail::sameSexpatGeometry(
               last.kernel_configuration, sexpat_cov_func->getConfInfo(),
               last.far_field_radius, sexpat_cov_func->farFieldRadius()) &&
           samePriors(last, *sexpat_cov_func) &&
           last.sigma2 == lik_gaussian->getSigma2() &&
           last.theta == sexpat_cov_func->combineParameters() &&
           sameMatrix(last.subset.R, fit_observation.R) &&
           sameMatrix(last.subset.E, fit_observation.E) &&
           sameMatrix(last.subset.G, fit_observation.G);
}

void GaussianProcessRegression::recordConvergedSubsetFit(
    const Observation& fit_observation, const std::vector<bool>& entry_mask)
{
    if (!skip_unchanged_subset_fit_ || !sexpat_cov_func || !lik_gaussian)
        return;
    ConvergedSubsetFit& last = converged_subset_fit_;
    last.valid = true;
    last.subset = fit_observation;
    last.theta = sexpat_cov_func->combineParameters();
    last.sigma2 = lik_gaussian->getSigma2();
    last.entry_mask = canonicalMask(entry_mask);
    last.optimization_mode = hyperparameter_optimization_mode_;
    last.objective_mode = hyperparameter_objective_mode_;
    last.lengthscale_floor = lengthscale_floor_;
    last.kappa_max = kappa_max_;
    last.principled_nugget = principled_nugget_;
    last.settings = scg_opt_settings;
    last.settings.active_parameters = canonicalMask(entry_mask);
    const PriorBase gaussian = sexpat_cov_func->getPriorParametersGaussian();
    const PriorBase sqrtt = sexpat_cov_func->getPriorParametersSqrtt();
    last.prior_gaussian[0] = gaussian.getMu();
    last.prior_gaussian[1] = gaussian.getS2();
    last.prior_gaussian[2] = gaussian.getNu();
    last.prior_sqrtt[0] = sqrtt.getMu();
    last.prior_sqrtt[1] = sqrtt.getS2();
    last.prior_sqrtt[2] = sqrtt.getNu();
    last.optimize_sigma2 = lik_gaussian->getOptimizeSigma2();
    last.constant_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    last.jitter_sigma2 = jitter_sigma2;
    last.model_profile = model_profile_;
    last.hssvd_backend = use_hssvd_backend_;
    last.atoms_config = atoms_config;
    last.kernel_configuration = sexpat_cov_func->getConfInfo();
    last.far_field_radius = sexpat_cov_func->farFieldRadius();
}

void GaussianProcessRegression::optimize(const Observation& observation)
{
    // A fit that returns before an evaluation must not report the previous
    // fit's objective.
    last_marginal_likelihood_ = std::numeric_limits<double>::quiet_NaN();
    const auto optimize_start = std::chrono::steady_clock::now();
    const double solve0 = linalg::teamSolveWallSeconds();
    const double factor0 = linalg::teamFactorWallSeconds();
    const double eigen0 = PhaseTimers::eigensolve_seconds;
    const double kernel0 = PhaseTimers::assembly_seconds;
    const double gradient0 = PhaseTimers::gradient_seconds;
    const double curvature0 = PhaseTimers::curvature_seconds;
    const double energy0 = PhaseTimers::energy_seconds;
    const double subset0 = PhaseTimers::subset_seconds;
    const double cache0 = PhaseTimers::cache_seconds;
    const double descriptor0 = PhaseTimers::descriptor_seconds;
    const double posterior0 = PhaseTimers::posterior_seconds;
    struct ExclusiveOptimize {
        std::chrono::steady_clock::time_point start;
        double solve0, factor0, eigen0, kernel0, gradient0, curvature0, energy0,
            subset0, cache0, descriptor0, posterior0;
        ~ExclusiveOptimize()
        {
            const double wall = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
            const double nested =
                (linalg::teamSolveWallSeconds() - solve0) +
                (linalg::teamFactorWallSeconds() - factor0) +
                (PhaseTimers::eigensolve_seconds - eigen0) +
                (PhaseTimers::assembly_seconds - kernel0) +
                (PhaseTimers::gradient_seconds - gradient0) +
                (PhaseTimers::curvature_seconds - curvature0) +
                (PhaseTimers::energy_seconds - energy0) +
                (PhaseTimers::subset_seconds - subset0) +
                (PhaseTimers::cache_seconds - cache0) +
                (PhaseTimers::descriptor_seconds - descriptor0) +
                (PhaseTimers::posterior_seconds - posterior0);
            PhaseTimers::schedule_seconds += std::max(0.0, wall - nested);
        }
    } exclusive_optimize{optimize_start, solve0,    factor0,     eigen0,
                         kernel0,        gradient0, curvature0,  energy0,
                         subset0,        cache0,    descriptor0, posterior0};
    detail::requireJointTrainingObservation(
        observation, "GaussianProcessRegression::optimize");
    if (wallClockLimitReached()) {
        failedOptimizer = true;
        last_fit_stop_reason_ = "wall-clock limit";
        // A stationarity probe can already have borrowed the frame factor
        // and returned. optimizer_attempted is still false here, and the
        // hyperparameters the probe published stay in place.
        publishDroppedObjectivePosterior(observation);
        return;
    }
    if (atomic_environment_model_) {
        clearModeRefitHint();
        fitAtomicEnvironmentModel(observation, true);
        return;
    }
    fitted_hyperparameter_density_.reset();
    if (hasPendingActivePosteriorRefit() || hasPendingResidualModelRefit()) {
        const bool select_components = hasPendingResidualModelRefit();
        const auto active =
            select_components
                ? std::vector<bool>(sexpat_cov_func->getLengthScaleRef().size(),
                                    true)
                : active_refit_lengths_;
        const bool skipped_setup = active_refit_setup_skipped_;
        clearModeRefitHint();
        const bool fitted = fitActivePosteriorImpl(
            observation, active, select_components, select_components);
        // An independent, anchor-conditioned residual expands the retained
        // posterior even when both components use the pair primitive. The
        // fitted candidate evidence determines which correction is retained.
        if (fitted) {
            has_been_optimized_ = true;
            return;
        }
        active_posterior_.reset();
        mode_refit_policy_.reset();
        if (skipped_setup)
            setHyperparameters(observation, atoms_config, false, false, false);
        if (report_level >= 1)
            log_man << "Active correction did not converge; refitting all GP "
                       "hyperparameters.\n";
    }
    active_posterior_.reset();
    if (has_been_optimized_ && scg_opt_settings.active_parameters.empty()) {
        // A full refit releases the seed's identifiability mask. Active
        // refits carry an explicit mask or an anchor-conditioned residual;
        // a changed target must not remain confined to the seed's amplitude.
        scg_opt_settings.active_parameters =
            fullRefitMask(sexpat_cov_func.get(), lik_gaussian.get());
    }
    if (sexpat_cov_func &&
        lengthScaleTiesActive(sexpat_cov_func->getLengthScaleRef().size())) {
        // Subset selection and identifiability use the same constrained
        // kernel as the objective, independently of tied members' inputs.
        Eigen::VectorXd tied = sexpat_cov_func->combineParameters();
        tieLengthScaleParameters(tied);
        setParameters(tied);
    }
    // The leave-one-out objectives use the pair-distance training geometry
    // that a composite chart kernel does not have; a charted Sexpat is
    // fitted on the marginal likelihood, whose gradient the chart kernel
    // provides in closed form, for the duration of this call.
    struct ObjectiveOverride {
        HyperparameterObjectiveMode& slot;
        const HyperparameterObjectiveMode saved;
        ObjectiveOverride(HyperparameterObjectiveMode& s,
                          HyperparameterObjectiveMode mode)
            : slot(s), saved(s)
        {
            slot = mode;
        }
        ~ObjectiveOverride()
        {
            slot = saved;
        }
    };
    std::optional<ObjectiveOverride> chart_objective;
    if (sexpat_cov_func && sexpat_cov_func->usesManifoldChart() &&
        hyperparameter_objective_mode_ != HyperparameterObjectiveMode::NLML) {
        chart_objective.emplace(hyperparameter_objective_mode_,
                                HyperparameterObjectiveMode::NLML);
    }
    const bool previously_optimized = has_been_optimized_;
    has_been_optimized_ = true;
    last_warm_start_infeasible_ = false;
    // A length scale held for a pooled subset is held for that fit only.
    struct ReleaseHeldLengthScales {
        std::vector<bool>& mask;
        const bool entry_empty;
        std::vector<std::size_t> slots;
        ~ReleaseHeldLengthScales()
        {
            if (slots.empty()) return;
            if (entry_empty) {
                mask.clear();
                return;
            }
            for (const std::size_t slot: slots)
                if (slot < mask.size()) mask[slot] = true;
        }
    } held_length_scales{scg_opt_settings.active_parameters,
                         scg_opt_settings.active_parameters.empty(),
                         {}};

    if (hyperparameter_optimization_mode_ ==
        HyperparameterOptimizationMode::INLA) {
        optimizeLaplaceINLA(observation);
        // An early wall-clock return inside INLA skips the full-data
        // rebuild. A prior stationarity probe may already have dropped the
        // scaled frame factor.
        publishDroppedObjectivePosterior(observation);
        return;
    }

    if (use_chem_factorized_hyper_) {
        optimizeChemistryFactorized(observation);
        // The descriptor-scale fallback runs the shared objective and
        // returns without the rebuild below. A scaled frame's borrowed
        // factor is not that posterior.
        publishDroppedObjectivePosterior(observation);
        return;
    }

    const int max_retries = 3;  // To prevent potential infinite loops
    int retry_count = 0;
    // Caller's hyperparameters. A wall-clock abort and a failed
    // full-data factorization put this vector back. An attempt that
    // fails without a strict improvement restores attempt_input, the
    // point published for that attempt, which is this vector only on
    // the first attempt.
    const Eigen::VectorXd entry_parameters =
        sexpat_cov_func->combineParameters();
    Eigen::VectorXd attempt_input = entry_parameters;
    bool retry_full_observation = false;
    bool optimizer_attempted = false;

    while (retry_count <= max_retries) {
        optimizer_state_->last_input_marginal_likelihood_nonfinite = false;
        if (wallClockLimitReached()) {
            failedOptimizer = true;
            last_fit_stop_reason_ = "wall-clock limit";
            break;
        }
        // 1. Select a subset of data for efficient optimization based on the
        // current history size.
        Observation optimization_observation =
            retry_full_observation ? observation
                                   : selectOptimizationSubset(observation);
        bool no_length_scales_resolved = false;
        if (!retry_full_observation &&
            optimization_row_pool_.size() ==
                static_cast<std::size_t>(observation.R.rows())) {
            for (const std::size_t slot: holdLengthScalesUnresolvedBySubset(
                     optimization_observation, &no_length_scales_resolved))
                held_length_scales.slots.push_back(slot);
        }

        // The minimizer depends on the selected rows and the start alone: an
        // append that leaves both as the last converged fit left them has no
        // objective to minimize, and the new rows are conditioned below at
        // the fitted theta.
        if (!retry_full_observation &&
            subsetFitUnchanged(optimization_observation)) {
            ++unchanged_subset_fit_skips_;
            last_fit_evaluations_ = 0;
            last_fit_budget_evaluations_ = 0;
            failedOptimizer = false;
            last_failed_fit_improved_ = false;
            if (report_level >= 1) {
                log_man << "The fit subset is unchanged since the last "
                           "converged fit; holding its hyperparameters.\n";
            }
            break;
        }

        // When pooling dropped the rows that resolved the length scales, the
        // remaining local footprint cannot identify either length scales or
        // signal variance (at a stationary point it is a critical-point jet
        // that collapses magnSigma2). Condition at the already-fitted theta
        // without charging the unchanged-subset-fit skip counter.
        if (!retry_full_observation && no_length_scales_resolved &&
            previously_optimized &&
            optimization_observation.R.rows() < observation.R.rows() &&
            sexpat_cov_func != nullptr) {
            const std::vector<bool> full_resolved =
                lengthScalesResolvedByRows(*sexpat_cov_func, observation.R);
            if (std::any_of(full_resolved.begin(), full_resolved.end(),
                            [](bool value) { return value; })) {
                last_fit_evaluations_ = 0;
                last_fit_budget_evaluations_ = 0;
                failedOptimizer = false;
                last_failed_fit_improved_ = false;
                if (report_level >= 1) {
                    log_man
                        << "Hyperparameter subset: none of the length scales "
                           "are resolved; conditioning at the fitted theta.\n";
                }
                break;
            }
        }
        const std::vector<bool> entry_mask = scg_opt_settings.active_parameters;
        if (optimizer_attempted) PhaseTimers::recordFitRestart();
        optimizer_attempted = true;

        // 2. Run the numerical optimization on the subset.
        // Pre-cache inverse distances: positions are fixed during optimization,
        // only lengthscales change.  This avoids redundant coordinate
        // extractions and norm computations on every iteration.
        {
            ScopedPhaseTimer cache_timer(PhaseTimers::cache_seconds);
            sexpat_cov_func->cacheDistances(optimization_observation.R,
                                            optimization_observation.R);
        }
        const Eigen::VectorXd fit_start = sexpat_cov_func->combineParameters();
        const int fit_evaluations_before = PhaseTimers::objective_count;
        Eigen::VectorXd optimized_parameters =
            performHyperparameterOptimization(optimization_observation);
        if (wallClockLimitReached()) {
            sexpat_cov_func->clearDistanceCache();
            failedOptimizer = true;
            last_fit_stop_reason_ = "wall-clock limit";
            setParameters(entry_parameters);
            break;
        }
        sexpat_cov_func->clearDistanceCache();
        PhaseTimers::recordFit(
            std::max(0, PhaseTimers::objective_count - fit_evaluations_before),
            fit_start.size() > 0 &&
                optimized_parameters.size() >= fit_start.size() &&
                (optimized_parameters.head(fit_start.size()) - fit_start)
                        .cwiseAbs()
                        .maxCoeff() <= scg_opt_settings.common.tolerance_sol);

        // A failed stationarity check can still leave a feasible improvement
        // of the same MAP objective. Preserve it without reporting convergence.
        if (failedOptimizer) {
            // A rejected L-BFGS recovery already put the feasible SCG point
            // in optimized_parameters. Keeping attempt_input here would
            // discard that restore while the stop reason still names it.
            // attempt_input is the point this attempt started from, so a
            // retry that does not improve cannot replace an earlier
            // feasible point with the hyperparameters from entry.
            const bool restored_scg_point =
                optimizer_state_->last_fallback_rejected;
            if (report_level >= 1) {
                log_man << "Hyperparameter optimizer did not converge; "
                        << (restored_scg_point
                                ? "restoring the earlier SCG point.\n"
                                : (last_failed_fit_improved_
                                       ? "retaining its feasible MAP "
                                         "improvement.\n"
                                       : "retaining the input "
                                         "hyperparameters.\n"));
            }
            setParameters(last_failed_fit_improved_ || restored_scg_point
                              ? optimized_parameters
                              : attempt_input);
            // The estimator is fixed by the configuration, not by the outcome
            // of the previous attempt: a subset fit that stalls keeps its
            // objective unless the subset carries no evaluable likelihood.
            const bool escalate =
                subset_failure_escalation_ || !last_failed_fit_evaluable_;
            if (escalate && !retry_full_observation &&
                optimization_observation.E.size() < observation.E.size()) {
                retry_full_observation = true;
                attempt_input = sexpat_cov_func->combineParameters();
                last_warm_start_infeasible_ = false;
                scg_opt_settings.active_parameters =
                    fullRefitMask(sexpat_cov_func.get(), lik_gaussian.get());
                mode_refit_policy_.reset();
                if (report_level >= 1) {
                    log_man << "Retrying the failed subset fit with all "
                            << observation.E.size()
                            << " retained observations and length scales.\n";
                }
                continue;
            }
            // A non-finite marginal at the input theta is recorded when the
            // retain above kept that input. A restored SCG point and a
            // feasible MAP improvement are different points and keep their
            // own stop reason. An illegal prior does not arrive here as a
            // NaN: the density throws before it divides by nu or s2.
            if (!restored_scg_point && !last_failed_fit_improved_ &&
                optimizer_state_->last_input_marginal_likelihood_nonfinite) {
                ++optimizer_state_->nonfinite_marginal_likelihood_rejections;
                last_fit_stop_reason_ = "non-finite marginal likelihood";
            }
            break;
        }

        // 3. Set the new parameters so they can be monitored.
        setParameters(optimized_parameters);
        attempt_input = sexpat_cov_func->combineParameters();
        if (retry_full_observation) break;
        {
            const double gradient_tolerance =
                std::min(scg_opt_settings.common.tolerance_func,
                         scg_opt_settings.common.tolerance_sol);
            if (std::isfinite(last_fit_gradient_norm_) &&
                last_fit_gradient_norm_ <= gradient_tolerance) {
                recordConvergedSubsetFit(optimization_observation, entry_mask);
            } else {
                converged_subset_fit_.valid = false;
            }
        }

        // 4. Monitor for instability. If it returns true, we need to retry.
        if (use_hod) {
            bool should_retry =
                monitorAndAdaptHyperparameters(optimized_parameters);

            if (should_retry) {
                retry_count++;
                if (report_level >= 1) {
                    log_man << "Instability detected. Re-running optimization "
                               "with an increased dataset. Attempt "
                            << retry_count << "/" << max_retries << ".\n";
                }
            } else {
                // Stability is acceptable, optimization is complete.
                if (report_level >= 1) {
                    log_man << "Hyperparameters appear stable. Finalizing "
                               "optimization.\n";
                }
                break;  // Exit the while loop
            }
        } else {
            // no oscillation check, just exit
            break;  // Exit the while loop
        }
    }

    if (retry_count > max_retries) {
        if (report_level >= 1) {
            log_man << "Warning: Reached max retries for optimization due to "
                       "persistent instability.\n";
        }
    }
    if (wallClockLimitReached()) {
        // The iteration that hit the deadline already restored the
        // hyperparameters it publishes. The factor still has to be the
        // posterior of those hyperparameters.
        publishDroppedObjectivePosterior(observation);
        return;
    }

    // 5. Update the model's internal state using the full dataset and the last
    // successful set of hyperparameters.
    updateModelWithFullData(observation);

    if (!is_decomposed_succesfully &&
        !optimizer_state_->last_fallback_rejected) {
        if (report_level >= 1) {
            log_man << "Reverting to the last feasible hyperparameters after "
                       "full-dataset factorization failed.\n";
        }
        setParameters(entry_parameters);
        updateModelWithFullData(observation);
    }

    // RFF layered predict: rebuild the random-feature model on the
    // freshly-fit kernel hyperparameters. Per-fit cost O(N D D_rff +
    // D_rff^3); per-call mean predict cost then drops from O(N (D+1))
    // to O(D_rff D), constant in N. Skipped when D_rff <= 0
    // (default; bit-identical to main). The LaplacePosteriorStamp
    // policy invalidates the slice/PSIS cache on the same boundary
    // so RFF stays in sync with the variance arm.
    // Skip the layered build when updateModelWithFullData already replaced
    // the exact solve with RFF (rff_replaces_exact_): the model is built
    // and the eigensolve was skipped, so rebuilding here would be pure
    // redundant work. The layered path remains for the below-cutoff case
    // where the exact decompose ran and RFF only accelerates the mean.
    if (rff_features_requested_ > 0 && is_decomposed_succesfully &&
        observation.E.size() > 0 && !rff_replaces_exact_) {
        // Overdetermined-BLR guard: the RFF design matrix has
        // n_obs * (1 + D) rows and D_rff columns. The Bayesian linear
        // regression needs the system to be at least 2x overdetermined
        // for the BLR posterior mean to be well-conditioned (otherwise
        // the predict mean is dominated by the prior and produces NaN
        // gradients downstream of the dimer). Skip the build until
        // the observation count crosses that threshold; the dispatch
        // then falls back to the cheap-mean MAP predict for the
        // early outer iters (when N is small enough that MAP is
        // already cheap anyway).
        const Eigen::Index n_obs = observation.R.rows();
        const Eigen::Index D = observation.R.cols();
        const Eigen::Index n_design = n_obs * (1 + D);
        if (n_design < 2 * static_cast<Eigen::Index>(rff_features_requested_)) {
            if (report_level >= 1) {
                log_man << "RFF layered predict: skipping build (n_design="
                        << n_design
                        << " < 2 * D_rff=" << 2 * rff_features_requested_
                        << "); MAP cross-cov path retained for this iter.\n";
            }
            rff_features_ = 0;
        } else {
            try {
                buildRFFModel(observation, rff_features_requested_);
                if (report_level >= 1) {
                    log_man << "RFF layered predict: built D_rff="
                            << rff_features_requested_ << " features on "
                            << n_obs << " observations (n_design=" << n_design
                            << ", backend="
                            << rff_model_.normalEquationBackendName() << ").\n";
                }
            } catch (const std::exception& ex) {
                // RFF build failure is non-fatal: the dispatch falls
                // back to MAP cross-cov + matvec. Log and continue.
                rff_features_ = 0;
                if (report_level >= 1) {
                    log_man << "RFF build failed: " << ex.what()
                            << "; falling back to exact GP predict.\n";
                }
            }
        }
    }

    // A collapsed output scale can leave the unit signal variance where
    // the MAP gradient sits just above the solver tolerance. The fit then
    // keeps its inputs and the posterior force is ~0. Retry once with the
    // gradient-implied output-scale floor. Do not seed magnSigma2: that
    // point is not stationary, and a gate on the derivative bound rewrites
    // fits that already predict the force.
    recoverCollapsedOutputScale(observation);
}

bool GaussianProcessRegression::posteriorMissesObservedForces(
    const Observation& observation)
{
    const Eigen::Index rows = observation.G.rows();
    const Eigen::Index cols = observation.G.cols();
    if (rows < 1 || cols < 1 || observation.R.rows() != rows ||
        observation.R.cols() != cols)
        return false;
    double observed = 0.0;
    for (Eigen::Index row = 0; row < rows; ++row) {
        const double squared = observation.G.row(row).squaredNorm();
        if (!std::isfinite(squared)) return false;
        observed += squared;
    }
    if (!(observed > 0.0) || !std::isfinite(observed)) return false;
    for (Eigen::Index i = 0; i < observation.E.size(); ++i) {
        if (!std::isfinite(observation.E.data()[i])) return false;
    }
    double predicted = 0.0;
    for (Eigen::Index row = 0; row < rows; ++row) {
        Observation query;
        query.R = observation.R.row(row);
        calculatePotentialDispatched(query);
        if (query.G.size() != cols) return true;
        const double squared = query.G.squaredNorm();
        if (!std::isfinite(squared)) return true;
        predicted += squared;
    }
    // Orders of magnitude, so a fit that already represents the force
    // is not rewritten.
    return predicted < 1.0e-12 * observed;
}

void GaussianProcessRegression::recoverCollapsedOutputScale(
    const Observation& observation)
{
    if (collapsed_scale_recovery_active_ || output_scale_floor_ ||
        output_scale_floor_once_ || disable_output_normalization_ ||
        !failedOptimizer || rff_features_requested_ > 0 || rff_auto_ ||
        sexpat_cov_func == nullptr)
        return;
    if (last_fit_stop_reason_ == nullptr ||
        std::strcmp(last_fit_stop_reason_, "library") != 0)
        return;
    const double floor = gradientImpliedOutputScaleFloor(observation);
    if (!(floor > 0.0) || !std::isfinite(y_scale_) || !(y_scale_ > 0.0) ||
        !(floor > 1.0e3 * y_scale_))
        return;

    struct Saved {
        double y_scale;
        double y_mean;
        bool y_mean_frozen;
        double physical_sigma2;
        double likelihood_sigma2;
        double constant_sigma2;
        Eigen::VectorXd theta;
        bool failed;
        bool improved;
        const char* stop;
        int iterations;
        int restarts;
        bool optimized;
        bool stalled;
        ScgStallScope stall_scope;
        std::vector<bool> active;
        std::deque<Eigen::VectorXd> history;
        SexpatCF::PriorState priors;
        double seed_length_scale;
        std::shared_ptr<const GeodesicHeatEnergyForceKernel> geodesic;
    };

    // Armed only once the retry has taken the snapshot, so a represented
    // force or a throw from the pre-check leaves the flags unset.
    struct Guard {
        GaussianProcessRegression* self = nullptr;
        ~Guard()
        {
            if (self == nullptr) return;
            self->collapsed_scale_recovery_active_ = false;
            self->output_scale_floor_once_ = false;
        }
    } guard;

    bool keep = false;
    bool started = false;
    std::optional<Saved> saved;
    const auto restore = [&]() {
        Saved& snap = *saved;
        output_scale_floor_once_ = false;
        // The retry's setHyperparameters rescaled the virtual derivative
        // pin and the geodesic heat weight with its output scale, and
        // reseeded the priors from the data.
        restoreOutputTransform(snap.y_mean, snap.y_scale, snap.y_mean_frozen);
        sexpat_cov_func->setGeodesicHeatKernel(snap.geodesic);
        sexpat_cov_func->restorePriorState(snap.priors);
        seed_length_scale_ = snap.seed_length_scale;
        sigma2 = snap.physical_sigma2;
        setParameters(snap.theta);
        if (lik_gaussian != nullptr)
            lik_gaussian->setSigma2(snap.likelihood_sigma2);
        if (const_cov_fun != nullptr)
            const_cov_fun->setConstSigma2(snap.constant_sigma2);
        failedOptimizer = snap.failed;
        last_failed_fit_improved_ = snap.improved;
        last_fit_stop_reason_ = snap.stop;
        last_fit_iterations_ = snap.iterations;
        last_fit_restarts_ = snap.restarts;
        has_been_optimized_ = snap.optimized;
        scg_stalled_ = snap.stalled;
        scg_stall_scope_ = snap.stall_scope;
        scg_opt_settings.active_parameters = snap.active;
        hyperparameter_history_.swap(snap.history);
        updateModelWithFullData(observation);
    };

    try {
        // A prediction can throw after the base fit has returned: a
        // kernel_float product with no device library throws in every
        // mode, and LAPLACE, SVGD and BMA have throws of their own. Keep
        // that throw in this handler.
        if (!posteriorMissesObservedForces(observation)) return;

        Saved snap{
            y_scale_,
            y_mean_,
            y_mean_frozen_,
            sigma2,
            lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0,
            const_cov_fun != nullptr ? const_cov_fun->getConstSigma2() : 0.0,
            sexpat_cov_func->combineParameters(),
            failedOptimizer,
            last_failed_fit_improved_,
            last_fit_stop_reason_,
            last_fit_iterations_,
            last_fit_restarts_,
            has_been_optimized_,
            scg_stalled_,
            scg_stall_scope_,
            scg_opt_settings.active_parameters,
            {},
            sexpat_cov_func->priorState(),
            seed_length_scale_,
            sexpat_cov_func->geodesicHeatKernel()};
        saved = std::move(snap);
        // Swap, do not copy. Copying the deque instantiates its element
        // operations, and the member is left empty for the retry.
        saved->history.swap(hyperparameter_history_);
        collapsed_scale_recovery_active_ = true;
        guard.self = this;
        started = true;
        if (report_level >= 1) {
            log_man << "Collapsed output scale hid the observed forces; "
                       "retrying once with the gradient-implied output-scale "
                       "floor.\n";
        }

        output_scale_floor_once_ = true;
        forgetRgminSessions();
        scg_opt_settings.active_parameters.clear();
        hyperparameter_history_.clear();
        has_been_optimized_ = false;
        failedOptimizer = false;
        last_failed_fit_improved_ = false;
        setHyperparameters(observation, atoms_config, true, true, true);
        output_scale_floor_once_ = false;
        optimize(observation);
        keep = !failedOptimizer && !posteriorMissesObservedForces(observation);
    } catch (const std::exception&) {
        // Absorbing std::bad_alloc is deliberate: restore the base fit.
        keep = false;
    }
    if (started && !keep) restore();
}

GaussianProcessRegression::MarginalLikelihoodReport
GaussianProcessRegression::optimizeMarginalLikelihood(
    const Observation& observation)
{
    detail::requireJointTrainingObservation(
        observation, "GaussianProcessRegression::optimizeMarginalLikelihood");
    if (model_profile_ != GPModelProfile::EXTENDED)
        throw std::logic_error(
            "prior-free marginal likelihood requires the EXTENDED model "
            "profile");
    if (atomic_environment_model_)
        throw std::logic_error(
            "prior-free marginal likelihood is unavailable for the atomic "
            "environment model");

    sexpat_cov_func->clearHierarchicalPrior();
    sexpat_cov_func->clearPcLengthScalePrior();
    sexpat_cov_func->setUseLogNormalMagnPrior(false);
    lik_gaussian->setOptimizeSigma2(true);
    // The companion fixed-parameter update is a Cholesky bordering
    // operation, so retain that exact factor as the fitted posterior.
    setHssvdBackend(false);
    setHyperparameterObjectiveMode(HyperparameterObjectiveMode::NLML);

    struct Restore {
        bool& flag;
        bool saved;
        int& history;
        int saved_history;
        int& latest;
        int saved_latest;
        bool& scg_stalled;
        bool saved_scg_stalled;
        ScgStallScope& scg_stall_scope;
        ScgStallScope saved_scg_stall_scope;
        ~Restore()
        {
            flag = saved;
            history = saved_history;
            latest = saved_latest;
            scg_stalled = saved_scg_stalled;
            scg_stall_scope = std::move(saved_scg_stall_scope);
        }
    } restore{unregularized_marginal_likelihood_,
              unregularized_marginal_likelihood_,
              fps_options.history,
              fps_options.history,
              fps_options.latest_points,
              fps_options.latest_points,
              scg_stalled_,
              scg_stalled_,
              scg_stall_scope_,
              scg_stall_scope_};
    // Switching to the prior-free marginal-likelihood objective or enabling
    // the trailing noise parameter changes the objective landscape and
    // parameter dimension: any warm quasi-Newton session or SCG-stall state
    // from an earlier MAP fit no longer describes this problem. The latch
    // is cleared only after Restore has saved the caller's copy.
    forgetRgminSessions();
    unregularized_marginal_likelihood_ = true;
    scg_stalled_ = false;
    scg_stall_scope_ = {};
    // This API fits the likelihood of exactly the supplied data, not the
    // adaptive optimization subset used by long-running searches.
    fps_options.history = static_cast<int>(observation.R.rows());
    fps_options.latest_points = 0;
    optimize(observation);
    int optimizer_restarts = 0;
    if (failedOptimizer) {
        // Safety net when the first start fails: if it did not reach a
        // decomposed signal-dominated iterate, reseed covariance and noise
        // scales from the observation's energy variance and descriptor
        // spread; otherwise continue from the retained feasible iterate
        // keeping its 3D quasi-Newton curvature memory.
        const int first_pass_iterations = last_fit_iterations_;
        // One frame variance. Output standardization leaves the frame at
        // scale 1, so this is the training noise. With output
        // standardization off the frame divides centered targets by their
        // RMS and the installed noise is in those raw units, so the
        // ceiling is that RMS squared: above 1 when the targets are wider
        // than 1, and below 1 when they are narrower.
        const double frame_scale = last_objective_frame_scale_;
        const double noise = lik_gaussian->getSigma2();
        const double noise_ceiling =
            (std::isfinite(frame_scale) && frame_scale > 0.0)
                ? frame_scale * frame_scale
                : 1.0;
        const bool signal_dominated =
            noise > 0.0 && noise < noise_ceiling && std::isfinite(noise);
        if (!last_failed_fit_improved_ || !is_decomposed_succesfully ||
            !signal_dominated) {
            const double noise_seed =
                (jitter_sigma2 > 0.0 && std::isfinite(jitter_sigma2))
                    ? std::max(1.0e-4, jitter_sigma2)
                    : 1.0e-4;
            // Reseeding installs the configured length-scale priors again.
            auto prior_state = sexpat_cov_func->priorState();
            setHyperparameters(observation, atoms_config, true, true, true);
            sexpat_cov_func->restorePriorState(std::move(prior_state));
            const double fitted_seed =
                trainingToPhysicalNoiseVariance(noise_seed);
            if (synchronizeEffectiveLikelihoodNoise(fitted_seed, nullptr) ==
                LikelihoodNoiseVarianceUpdate::Invalid) {
                lik_gaussian->setSigma2(noise_seed);
                sigma2 = fitted_seed;
                last_effective_training_sigma2_ = noise_seed;
                invalidateLikelihoodNoiseDependentState();
            } else {
                invalidateLikelihoodNoiseDependentState();
            }
            scg_stalled_ = false;
            scg_stall_scope_ = {};
            forgetRgminSessions();
        }
        failedOptimizer = false;
        ++optimizer_restarts;
        optimize(observation);
        last_fit_iterations_ += first_pass_iterations;
    }
    last_fit_restarts_ = optimizer_restarts;
    if (failedOptimizer)
        throw std::runtime_error(
            "prior-free marginal-likelihood optimizer did not converge");
    if (!is_decomposed_succesfully ||
        !hasTrainingCholeskyFactor(R_matrix.rows()))
        throw std::runtime_error(
            "prior-free marginal-likelihood fit did not produce a posterior");

    MarginalLikelihoodReport report;
    const double output_scale = outputScale();
    if (!(output_scale > 0.0) || !std::isfinite(output_scale))
        throw std::runtime_error(
            "prior-free marginal-likelihood output scale is invalid");
    Eigen::Index report_rows = b.size();
    double log_determinant = 2.0 * trainingSolver().halfLogDeterminant();
    double quadratic = b.squaredNorm();
    if (rigid_deflation_.isActiveForFullOrder(R_matrix.rows())) {
        report_rows = R_matrix.rows();
        log_determinant += rigid_deflation_.rigid_logdet_only;
        quadratic += rigid_deflation_.rigid_quad_term;
    }
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        const auto parts = device_posterior_->objectiveParts();
        report_rows = device_posterior_->order();
        log_determinant = 2.0 * parts[0];
        quadratic = parts[1];
    }
#endif
    const double physical_log_scale =
        static_cast<double>(report_rows) * 2.0 * numerics::log(output_scale);
    report.log_determinant = log_determinant + physical_log_scale;
    report.quadratic = quadratic;
    report.objective =
        0.5 * static_cast<double>(report_rows) * numerics::log(2.0 * M_PI) +
        0.5 * report.log_determinant + 0.5 * report.quadratic;
    if (!std::isfinite(report.objective))
        throw std::runtime_error(
            "prior-free marginal-likelihood objective is not finite");
    report.signal_variance =
        trainingToPhysicalNoiseVariance(sexpat_cov_func->getMagnSigma2());
    report.noise_variance = sigma2;
    report.length_scales = Eigen::Map<const Eigen::VectorXd>(
        sexpat_cov_func->getLengthScaleRef().data(),
        sexpat_cov_func->getLengthScaleRef().size());
    report.iterations = last_fit_iterations_;
    report.optimizer_restarts = optimizer_restarts;
    return report;
}

bool GaussianProcessRegression::appendFixedHyperparameters(
    const Observation& full_observation)
{
    detail::requireJointTrainingObservation(
        full_observation,
        "GaussianProcessRegression::appendFixedHyperparameters");
    const Eigen::Index old_n = full_fit_observations_.R.rows();
    if (!has_been_optimized_ || !is_decomposed_succesfully || old_n <= 0 ||
        full_observation.R.rows() <= old_n ||
        full_observation.R.cols() != full_fit_observations_.R.cols() ||
        full_observation.G.cols() != full_fit_observations_.G.cols() ||
        !(full_observation.R.topRows(old_n).array() ==
          full_fit_observations_.R.array())
             .all() ||
        full_fit_observations_.E.size() != old_n ||
        !detail::energyVectorPrefixEquals(full_observation.E,
                                          full_fit_observations_.E) ||
        !(full_observation.G.topRows(old_n).array() ==
          full_fit_observations_.G.array())
             .all() ||
        !trainingFactorAppendable(full_observation.R.rows())) {
        return false;
    }

    struct RequireAppend {
        bool& flag;
        ~RequireAppend()
        {
            flag = false;
        }
    } require{require_factor_append_};
    const Observation previous_observation = full_fit_observations_;
    require_factor_append_ = true;
    try {
        updateModelWithFullData(full_observation);
    } catch (...) {
        require_factor_append_ = false;
        try {
            updateModelWithFullData(previous_observation);
        } catch (...) {
            // Preserve the original append exception for the C API boundary.
        }
        throw;
    }
    if (is_decomposed_succesfully) return true;

    // A rejected border must leave the fitted posterior usable. The old
    // factor signature is still live because the append path commits L and C
    // only after the Schur complement factors successfully.
    require_factor_append_ = false;
    updateModelWithFullData(previous_observation);
    return false;
}

GaussianProcessRegression::ForceCalibrationReport
GaussianProcessRegression::calibrateHeldOutForces(
    const Observation& held_out, const double nominal_probability)
{
    const double central_probability = 0.5 * (1.0 + nominal_probability);
    if (!(nominal_probability > 0.0 && nominal_probability < 1.0) ||
        !(central_probability < 1.0) || held_out.R.rows() <= 0 ||
        held_out.R.cols() <= 0 || held_out.G.rows() != held_out.R.rows() ||
        held_out.G.cols() != held_out.R.cols() || !held_out.R.allFinite() ||
        !held_out.G.allFinite()) {
        throw std::invalid_argument(
            "held-out force calibration requires finite matching positions "
            "and gradients and a nominal probability in (0,1)");
    }

    Observation mean;
    mean.R = held_out.R;
    calculatePotentialDispatched(mean);
    struct RestoreVarianceConvention {
        GaussianProcessRegression& model;
        VarianceConvention saved;
        ~RestoreVarianceConvention()
        {
            model.setVarianceConvention(saved);
        }
    } restore_variance{*this, varianceConvention()};
    setVarianceConvention(VarianceConvention::Latent);
    Observation variance;
    variance.R = held_out.R;
    calculateVarianceDispatched(variance);
    if (mean.G.rows() != held_out.G.rows() ||
        mean.G.cols() != held_out.G.cols() ||
        variance.G.rows() != held_out.G.rows() ||
        variance.G.cols() != held_out.G.cols()) {
        throw std::runtime_error("held-out force prediction shape mismatch");
    }

    const double reported_scale = reportedVarianceCalibrationFactor();
    if (!(reported_scale > 0.0) || !std::isfinite(reported_scale))
        throw std::runtime_error("posterior variance scale is invalid");
    const double quantile = math::DistributionFunctions().normalCDFInverse(
        central_probability, 0.0, 1.0);
    double sum = 0.0;
    double sumsq = 0.0;
    double sum_log_predictive_density = 0.0;
    std::size_t covered = 0;
    std::vector<double> standardized;
    standardized.reserve(static_cast<std::size_t>(held_out.G.size()));
    for (Eigen::Index row = 0; row < held_out.G.rows(); ++row) {
        for (Eigen::Index col = 0; col < held_out.G.cols(); ++col) {
            const double raw_variance = variance.G(row, col) / reported_scale;
            // A kernel may make symmetry-protected force components exactly
            // deterministic. They carry no calibration information when the
            // residual is also exactly zero, so omit them without introducing
            // a numerical variance floor.
            const double residual = mean.G(row, col) - held_out.G(row, col);
            if (raw_variance == 0.0 && residual == 0.0) continue;
            if (!(raw_variance > 0.0) || !std::isfinite(raw_variance))
                throw std::runtime_error(
                    "held-out posterior force variance is not positive at "
                    "component " +
                    std::to_string(row * held_out.G.cols() + col) + ": " +
                    std::to_string(raw_variance));
            // Force residual F_true-F_mean equals G_mean-G_true.
            const double z = residual / std::sqrt(raw_variance);
            if (!std::isfinite(z))
                throw std::runtime_error(
                    "held-out standardized force residual is not finite");
            standardized.push_back(z);
            sum += z;
            sumsq += z * z;
            sum_log_predictive_density -=
                0.5 * (numerics::log(2.0 * M_PI * raw_variance) + z * z);
            if (std::abs(z) <= quantile) ++covered;
        }
    }
    if (standardized.empty())
        throw std::runtime_error(
            "held-out force calibration has no stochastic components");

    ForceCalibrationReport report;
    report.components = standardized.size();
    report.nominal_probability = nominal_probability;
    report.posterior_variance_scale = reported_scale;
    report.mean_standardized_residual =
        sum / static_cast<double>(report.components);
    report.rms_standardized_residual =
        std::sqrt(sumsq / static_cast<double>(report.components));
    report.calibration_scale = report.rms_standardized_residual;
    report.mean_log_predictive_density =
        sum_log_predictive_density / static_cast<double>(report.components);
    report.empirical_coverage =
        static_cast<double>(covered) / static_cast<double>(report.components);
    std::size_t calibrated_covered = 0;
    for (const double z: standardized)
        if (std::abs(z) <= quantile * report.calibration_scale)
            ++calibrated_covered;
    report.calibrated_coverage = static_cast<double>(calibrated_covered) /
                                 static_cast<double>(report.components);
    return report;
}

/**
 * @brief Select a hyperparameter-optimization subset via FPS-EMD.
 *
 * FPS-EMD (Goswami & Jonsson, ChemPhysChem 27 (2025),
 * doi:10.1002/cphc.202500730) is a hyperparameter subset: full X stays
 * for prediction. Keep fps_options.latest_points (default 2) most
 * recent observations, then greedy-maximin the remainder of
 * fps_options.history on fps_options.metric (default EMD). The
 * force_threshold gate is +inf and does not drop points.
 *
 * @param full_observation The complete set of observations.
 * @return The kept rows of full_observation, in ascending order.
 */
std::vector<int> GaussianProcessRegression::selectOptimizationSubsetRows(
    const Observation& full_observation) const
{
    return selectFarthestPointRows(full_observation, fps_options.history,
                                   /*fit_subset=*/true);
}

std::vector<int> GaussianProcessRegression::farthestPointObservationRows(
    const Observation& observation, int count) const
{
    return selectFarthestPointRows(observation, count, /*fit_subset=*/false);
}

std::vector<int> GaussianProcessRegression::selectFarthestPointRows(
    const Observation& full_observation, int count, bool fit_subset) const
{
    ScopedPhaseTimer subset_timer(PhaseTimers::subset_seconds);
    const int num_optimization_points = count;
    const int num_latest_points = fps_options.latest_points;
    const int num_total_points = full_observation.R.rows();
    // TODO(rg): Make this a configurable parameter
    const double force_threshold = std::numeric_limits<double>::infinity();
    std::vector<int> valid_indices;
    valid_indices.reserve(num_total_points);
    std::vector<int> required_indices;
    // The fit subset honours the rows a caller requires and the pool it
    // draws from; a training-set cap selects from every row.
    const bool have_required =
        fit_subset &&
        optimization_required_positions_.cols() == full_observation.R.cols();

    const bool pooled =
        fit_subset &&
        static_cast<int>(optimization_row_pool_.size()) == num_total_points;
    for (int i = 0; i < num_total_points; ++i) {
        bool required = false;
        if (have_required)
            for (Eigen::Index row = 0;
                 row < optimization_required_positions_.rows(); ++row)
                if ((full_observation.R.row(i).array() ==
                     optimization_required_positions_.row(row).array())
                        .all()) {
                    required = true;
                    break;
                }
        if (!required && pooled &&
            !optimization_row_pool_[static_cast<std::size_t>(i)])
            continue;
        double max_force = 0.0;
        bool finite_force = true;
        for (int j = 0; j < full_observation.G.cols(); ++j) {
            const double component = full_observation.G(i, j);
            if (!std::isfinite(component)) {
                finite_force = false;
                break;
            }
            max_force = std::max(max_force, std::abs(component));
        }
        if (finite_force && max_force < force_threshold) {
            valid_indices.push_back(i);
            if (required) required_indices.push_back(i);
        }
    }

    const int num_valid_points = valid_indices.size();

    if (num_valid_points <= num_optimization_points) return valid_indices;

    // --- Combined Latest + Farthest Point Sampling (FPS) on VALID points ---
    aux::Distance distance_calculator;
    std::vector<int> selected_indices = required_indices;
    std::unordered_set<int> selected_indices_set(required_indices.begin(),
                                                 required_indices.end());
    const int actual_latest_points =
        std::min(num_latest_points, num_valid_points);
    const int subset_size =
        std::max({num_optimization_points, actual_latest_points,
                  static_cast<int>(required_indices.size())});

    // 1. Start with the 'num_latest_points' most recent *valid* points.
    for (int i = 0; i < actual_latest_points &&
                    static_cast<int>(selected_indices.size()) < subset_size;
         ++i) {
        int current_idx = valid_indices[num_valid_points - 1 - i];
        if (selected_indices_set.insert(current_idx).second)
            selected_indices.push_back(current_idx);
    }
    const int num_fps_points_to_select =
        std::max(0, subset_size - static_cast<int>(selected_indices.size()));

    if (num_fps_points_to_select > 0) {
        // --- FPS Implementation for the remaining points ---
        std::unordered_map<int, double> min_dists_map;
        const Eigen::Index n_cols = full_observation.R.cols();

        // Pre-allocate reusable buffers outside loops
        FieldMatrixd candidate_coord(1, n_cols);
        FieldMatrixd ref_coord(1, n_cols);
        FieldMatrixd dist_matrix;

        // Helper lambda to compute distance between two single-row coords
        auto compute_dist = [&](const FieldMatrixd& c1,
                                const FieldMatrixd& c2) -> double {
            switch (fps_options.metric) {
                case DistanceMetricType::MAX_1D_LOG:
                    distance_calculator.dist_max1Dlog(
                        c1, c2, this->atoms_config, dist_matrix);
                    break;
                case DistanceMetricType::EMD:
                    distance_calculator.dist_emd(c1, c2, this->atoms_config,
                                                 dist_matrix);
                    break;
                case DistanceMetricType::RMSD:
                    distance_calculator.dist_rmsd(c1, c2, this->atoms_config,
                                                  dist_matrix);
                    break;
                default:
                    throw("Invalid distance metric for FPS.");
            }
            return dist_matrix(0, 0);
        };

        // Initialize min_dists for all valid, unselected points
        for (int candidate_idx: valid_indices) {
            if (selected_indices_set.count(candidate_idx) == 0) {
                double current_min_dist = std::numeric_limits<double>::max();
                candidate_coord.row(0) = full_observation.R.row(candidate_idx);

                for (int latest_idx: selected_indices) {
                    ref_coord.row(0) = full_observation.R.row(latest_idx);
                    current_min_dist =
                        std::min(current_min_dist,
                                 compute_dist(candidate_coord, ref_coord));
                }
                min_dists_map[candidate_idx] = current_min_dist;
            }
        }

        // 2. Iteratively select the remaining FPS points.
        for (int i = 0; i < num_fps_points_to_select; ++i) {
            std::vector<std::pair<int, double>> candidate_distances;
            candidate_distances.reserve(min_dists_map.size());
            for (auto const& [idx, dist]: min_dists_map) {
                candidate_distances.emplace_back(idx, dist);
            }
            const int farthest_point_idx =
                chooseFarthestPointDeterministic(candidate_distances);

            if (farthest_point_idx != -1) {
                selected_indices.push_back(farthest_point_idx);
                selected_indices_set.insert(farthest_point_idx);
                min_dists_map.erase(farthest_point_idx);

                ref_coord.row(0) = full_observation.R.row(farthest_point_idx);

                for (auto& [candidate_idx, current_min_dist]: min_dists_map) {
                    candidate_coord.row(0) =
                        full_observation.R.row(candidate_idx);
                    current_min_dist =
                        std::min(current_min_dist,
                                 compute_dist(candidate_coord, ref_coord));
                }
            } else {
                break;
            }
        }
    }

    std::sort(selected_indices.begin(), selected_indices.end());
    return selected_indices;
}

std::vector<std::size_t>
GaussianProcessRegression::holdLengthScalesUnresolvedBySubset(
    const Observation& subset, bool* resolved_none)
{
    // A pooled subset is the search's own footprint, and those rows can
    // lie a few thousandths of an angstrom apart. Fitting a length scale
    // they do not resolve moves it by an order of magnitude on the priors
    // alone; the posterior conditioned at those parameters is flat beside
    // the rows, and its curvature is the prior mean's. Such a length scale
    // keeps its value. When at least one length scale is resolved, the
    // signal and likelihood variances still fit. When none is and
    // hyperparameters were already fitted, the fit conditions at the
    // fitted theta.
    if (resolved_none != nullptr) *resolved_none = false;
    if (!sexpat_cov_func || sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel())
        return {};
    std::vector<bool> resolved =
        lengthScalesResolvedByRows(*sexpat_cov_func, subset.R);
    const Eigen::Index count = static_cast<Eigen::Index>(resolved.size());
    if (lengthScaleTiesActive(count)) {
        // A tie group moves as one length scale.
        std::vector<bool> group(resolved.size(), false);
        for (Eigen::Index t = 0; t < count; ++t)
            if (resolved[static_cast<std::size_t>(t)])
                group[static_cast<std::size_t>(
                    length_scale_ties_.leader[static_cast<std::size_t>(t)])] =
                    true;
        for (Eigen::Index t = 0; t < count; ++t)
            resolved[static_cast<std::size_t>(t)] =
                group[static_cast<std::size_t>(
                    length_scale_ties_.leader[static_cast<std::size_t>(t)])];
    }
    const bool none =
        !resolved.empty() && std::none_of(resolved.begin(), resolved.end(),
                                          [](bool value) { return value; });
    if (resolved_none != nullptr) *resolved_none = none;
    if (std::all_of(resolved.begin(), resolved.end(),
                    [](bool value) { return value; }))
        return {};
    std::vector<bool>& mask = scg_opt_settings.active_parameters;
    if (mask.empty())
        mask = fullRefitMask(sexpat_cov_func.get(), lik_gaussian.get());
    if (mask.size() < 1 + resolved.size()) return {};
    std::vector<std::size_t> held_slots;
    for (Eigen::Index k = 0; k < count; ++k) {
        const std::size_t slot = static_cast<std::size_t>(1 + k);
        if (resolved[static_cast<std::size_t>(k)] || !mask[slot]) continue;
        mask[slot] = false;
        held_slots.push_back(slot);
    }
    const auto held = held_slots.size();
    if (held > 0 && report_level >= 1)
        log_man << "Hyperparameter subset: " << subset.R.rows()
                << " rows span less than one length scale in " << held << " of "
                << count
                << " pair types; those length scales keep their values.\n";
    return held_slots;
}

/**
 * @brief Select a hyperparameter-optimization subset via FPS-EMD.
 *
 * FPS-EMD (Goswami & Jonsson, ChemPhysChem 27 (2025),
 * doi:10.1002/cphc.202500730) is a hyperparameter subset: full X stays
 * for prediction. Keep fps_options.latest_points (default 2) most
 * recent observations, then greedy-maximin the remainder of
 * fps_options.history on fps_options.metric (default EMD). The
 * force_threshold gate is +inf and does not drop points.
 *
 * @param full_observation The complete set of observations.
 * @return An Observation object containing the selected subset.
 */
Observation GaussianProcessRegression::selectOptimizationSubset(
    const Observation& full_observation) const
{
    Observation optimization_observation;
    const int num_total_points = full_observation.R.rows();
    const bool energy_is_row_vector =
        full_observation.E.rows() == 1 &&
        full_observation.E.cols() == num_total_points;
    const std::vector<int> selected_indices =
        selectOptimizationSubsetRows(full_observation);
    const int num_final = selected_indices.size();
    optimization_observation.R.resize(num_final, full_observation.R.cols());
    optimization_observation.R.setZero();
    if (energy_is_row_vector) {
        optimization_observation.E.resize(1, num_final);
    } else {
        optimization_observation.E.resize(num_final, full_observation.E.cols());
    }
    optimization_observation.E.setZero();
    optimization_observation.G.resize(num_final, full_observation.G.cols());
    optimization_observation.G.setZero();
    for (int i = 0; i < num_final; ++i) {
        const int idx = selected_indices[i];
        optimization_observation.R.row(i) = full_observation.R.row(idx);
        if (energy_is_row_vector) {
            optimization_observation.E(0, i) = full_observation.E(0, idx);
        } else {
            optimization_observation.E.row(i) = full_observation.E.row(idx);
        }
        optimization_observation.G.row(i) = full_observation.G.row(idx);
    }
    return optimization_observation;
}

int GaussianProcessRegression::chooseFarthestPointDeterministic(
    const std::vector<std::pair<int, double>>& candidate_distances,
    double tolerance)
{
    double max_min_dist = -std::numeric_limits<double>::infinity();
    int farthest_point_idx = -1;

    for (const auto& [idx, dist]: candidate_distances) {
        if (dist > max_min_dist + tolerance) {
            max_min_dist = dist;
            farthest_point_idx = idx;
            continue;
        }

        if (std::abs(dist - max_min_dist) <= tolerance &&
            (farthest_point_idx == -1 || idx < farthest_point_idx)) {
            farthest_point_idx = idx;
        }
    }

    return farthest_point_idx;
}

GaussianProcessRegression::OptimizationObjectiveFrameGuard::
    OptimizationObjectiveFrameGuard(GaussianProcessRegression& model)
    : model_(&model)
{
}

GaussianProcessRegression::OptimizationObjectiveFrameGuard::
    ~OptimizationObjectiveFrameGuard()
{
    restore();
}

void GaussianProcessRegression::OptimizationObjectiveFrameGuard::enter(
    Eigen::VectorXd& targets, Eigen::Index energy_count, Eigen::VectorXd* theta)
{
    restore();
    frame_ =
        model_->enterOptimizationObjectiveFrame(targets, energy_count, theta);
    theta_ = theta;
    active_ = true;
}

void GaussianProcessRegression::OptimizationObjectiveFrameGuard::leave(
    Eigen::VectorXd* theta)
{
    if (!active_) return;
    model_->leaveOptimizationObjectiveFrame(frame_, theta);
    active_ = false;
}

const GaussianProcessRegression::OptimizationObjectiveFrame&
GaussianProcessRegression::OptimizationObjectiveFrameGuard::frame() const
{
    return frame_;
}

void GaussianProcessRegression::OptimizationObjectiveFrameGuard::
    restore() noexcept
{
    if (!active_ || model_ == nullptr) return;
    model_->leaveOptimizationObjectiveFrame(frame_, theta_);
    active_ = false;
}

GaussianProcessRegression::OptimizationObjectiveFrame
GaussianProcessRegression::enterOptimizationObjectiveFrame(
    Eigen::VectorXd& targets, Eigen::Index energy_count, Eigen::VectorXd* theta)
{
    OptimizationObjectiveFrame frame;
    objective_frame_active_ = false;
    objective_frame_borrowed_factor_ = false;
    frame.saved_likelihood_sigma2 =
        lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
    frame.saved_jitter_sigma2 = jitter_sigma2;
    frame.has_const_covariance = static_cast<bool>(const_cov_fun);
    frame.saved_const_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    frame.saved_sigma2 = sigma2;
    if (sexpat_cov_func) {
        frame.saved_kernel = true;
        frame.saved_magn_sigma2 = sexpat_cov_func->getMagnSigma2();
        frame.saved_length_scales = sexpat_cov_func->getLengthScaleRef();
    }

    if (disable_output_normalization_) {
        // Center the energy block first (standardizeTargets divides by
        // y_scale_ == 1 under this flag, so it centers only). RMS-scaling
        // RAW absolute targets makes the frame scale |mean(E)|-sized: the
        // objective then fits a near-constant O(1) energy signal with
        // crushed gradients, and the exit un-shift multiplies the fitted
        // signal variance by rms^2 ~ E_abs^2 (observed as magnSigma2
        // exploding to ~4e4 on raw PET-MAD energies). Centered targets
        // give an eV-scale rms and a benign scale-free objective frame.
        standardizeTargets(targets, energy_count);
        const Eigen::Index m = targets.size();
        if (m > 0) {
            const double rms =
                std::sqrt(targets.squaredNorm() / static_cast<double>(m));
            if (std::isfinite(rms) && rms > 0.0) {
                frame.target_scale = rms;
                targets /= frame.target_scale;
            }
        }
    } else {
        standardizeTargets(targets, energy_count);
    }

    if (frame.target_scale != 1.0) {
        objective_frame_active_ = true;
        const double log_scale = std::log(frame.target_scale);
        if (theta != nullptr && theta->size() > 0) {
            (*theta)(0) -= 2.0 * log_scale;
        }

        const double inv_c2 = 1.0 / (frame.target_scale * frame.target_scale);
        if (lik_gaussian) {
            lik_gaussian->setSigma2(frame.saved_likelihood_sigma2 * inv_c2);
        }
        // Keep the saved finite jitter when scaling overflows. The
        // non-finite product is not installed, so leave still restores
        // the value the caller stored.
        const double scaled_jitter = frame.saved_jitter_sigma2 * inv_c2;
        if (std::isfinite(scaled_jitter)) jitter_sigma2 = scaled_jitter;
        if (const_cov_fun) {
            const_cov_fun->setConstSigma2(frame.saved_const_sigma2 * inv_c2);
        }
        if (sexpat_cov_func &&
            usesClassicJointEnergyForcePrior(model_profile_)) {
            // The prior is a Student-t density on sqrt(signal variance).
            // Its location and scale follow the target units; the induced
            // log-variance density and its derivatives are invariant.
            frame.saved_magnitude_prior =
                sexpat_cov_func->getPriorParametersSqrtt();
            PriorBase prior = *frame.saved_magnitude_prior;
            prior.setMu(prior.getMu() / frame.target_scale);
            prior.setS2(prior.getS2() * inv_c2);
            sexpat_cov_func->setPriorParametersSqrtt(prior);
        }
    }

    return frame;
}

void GaussianProcessRegression::leaveOptimizationObjectiveFrame(
    const OptimizationObjectiveFrame& frame, Eigen::VectorXd* theta) noexcept
{
    const bool borrowed = objective_frame_borrowed_factor_;
    objective_frame_active_ = false;
    objective_frame_borrowed_factor_ = false;
    if (frame.target_scale == 1.0) return;

    if (lik_gaussian) {
        lik_gaussian->setSigma2(frame.saved_likelihood_sigma2);
    }
    jitter_sigma2 = frame.saved_jitter_sigma2;
    if (frame.has_const_covariance && const_cov_fun) {
        const_cov_fun->setConstSigma2(frame.saved_const_sigma2);
    }
    if (frame.saved_magnitude_prior && sexpat_cov_func) {
        sexpat_cov_func->setPriorParametersSqrtt(*frame.saved_magnitude_prior);
    }
    // The sigma2 member is the caller's output-noise variance. The
    // objective's setParameters writes the frame-scaled likelihood when
    // that variance is in the theta, and a later setParameters rewrites
    // the member only when the returned vector still carries that entry.
    // Put back the value saved at entry. The likelihood seed is a
    // different number when noise is not being learned.
    sigma2 = frame.saved_sigma2;
    if (frame.saved_kernel && sexpat_cov_func) {
        sexpat_cov_func->setMagnSigma2(frame.saved_magn_sigma2);
        auto& lengths = sexpat_cov_func->getLengthScaleRef();
        const FieldMatrixd& saved = frame.saved_length_scales;
        if (lengths.rows() == saved.rows() && lengths.cols() == saved.cols()) {
            const Eigen::Index n = lengths.size();
            double* dst = lengths.data();
            const double* src = saved.data();
            for (Eigen::Index i = 0; i < n; ++i)
                dst[i] = src[i];
        }
        sexpat_cov_func->clearDistanceCache();
    }

    if (theta != nullptr && theta->size() > 0) {
        (*theta)(0) += 2.0 * std::log(frame.target_scale);
        // A trailing likelihood-noise entry is a variance in frame units
        // and un-scales exactly like the log-magnitude.
        if (hasTrailingLikelihoodNoiseParameter(*theta)) {
            (*theta)(theta->size() - 1) += 2.0 * std::log(frame.target_scale);
        }
    }
    // The objective replaced C and L at the scaled theta. Drop that factor
    // on every exit, including a throw. The caller publishes the physical
    // posterior with the hyperparameters it keeps.
    if (borrowed) {
        invalidateTrainingFactorCache();
        objective_factor_needs_refit_ = true;
    }
}

/**
 * @brief Performs the numerical optimization of hyperparameters.
 *
 * This function assembles the necessary matrices from the observation subset,
 * invokes the chosen optimization algorithm, and returns the optimized
 * parameters.
 *
 * @param opt_observation The subset of data to use for optimization.
 * @return An Eigen::VectorXd containing the optimized hyperparameters.
 */
struct GaussianProcessRegression::RefitTrustReport::State {
    struct Row {
        double force_sd;
        double force_error;
    };

    State(const GaussianProcessRegression& model, const Observation& acquired,
          ConvergenceNormType norm, std::vector<Row> values)
        : owner(&model),
          likelihood(model.lik_gaussian.get()),
          posterior(model.currentLaplacePosteriorStamp()),
          factor_epoch(model.factor_epoch_),
          geometry_noise_revision(
              model.lik_gaussian ? model.lik_gaussian->geometryNoiseRevision()
                                 : 0),
          active_posterior(model.active_posterior_),
          uncertainty_mode(model.uncertainty_mode_),
          optimization_mode(model.hyperparameter_optimization_mode_),
          active_refits(model.active_posterior_refits_),
          hssvd(model.use_hssvd_backend_),
          rff(model.rff_replaces_exact_),
          precision(model.use_precision_),
          fitted(model.has_been_optimized_),
          decomposed(model.is_decomposed_succesfully),
          factor_available(
              model.hasTrainingCholeskyFactor(model.R_matrix.rows())),
          output_mean(model.y_mean_),
          output_scale(model.y_scale_),
          variance_calibration(model.reportedVarianceCalibrationFactor()),
          variance_convention(model.variance_convention_),
          variance_subset_configurations(model.variance_subset_configurations_),
          variance_subset_forced_ids(model.variance_subset_forced_ids_),
          observations(acquired),
          force_norm(norm),
          rows(std::move(values)),
          factor_identity(model.serial_factor_signature_)
    {
        // MAP trust is the factor signature of the live posterior. An
        // active posterior freezes a kernel copy, so its report stays
        // valid across a later edit of the session kernel.
    }

    bool matches(const GaussianProcessRegression& model,
                 const Observation& acquired, ConvergenceNormType norm) const
    {
        // Integrated uncertainty can update its quadrature during prediction.
        // Reuse is confined to the fixed MAP posterior represented by this
        // stamp.
        if (!model.active_posterior_ &&
            !model.serialFactorSignatureMatches(factor_identity))
            return false;
        return uncertainty_mode == UncertaintyMode::MAP && owner == &model &&
               likelihood == model.lik_gaussian.get() &&
               factor_epoch == model.factor_epoch_ &&
               geometry_noise_revision ==
                   (model.lik_gaussian
                        ? model.lik_gaussian->geometryNoiseRevision()
                        : 0) &&
               active_posterior == model.active_posterior_ &&
               uncertainty_mode == model.uncertainty_mode_ &&
               optimization_mode == model.hyperparameter_optimization_mode_ &&
               active_refits == model.active_posterior_refits_ &&
               hssvd == model.use_hssvd_backend_ &&
               rff == model.rff_replaces_exact_ &&
               precision == model.use_precision_ &&
               fitted == model.has_been_optimized_ &&
               decomposed == model.is_decomposed_succesfully &&
               factor_available ==
                   model.hasTrainingCholeskyFactor(model.R_matrix.rows()) &&
               output_mean == model.y_mean_ && output_scale == model.y_scale_ &&
               variance_calibration ==
                   model.reportedVarianceCalibrationFactor() &&
               variance_convention == model.variance_convention_ &&
               variance_subset_configurations ==
                   model.variance_subset_configurations_ &&
               variance_subset_forced_ids ==
                   model.variance_subset_forced_ids_ &&
               force_norm == norm &&
               rows.size() == static_cast<std::size_t>(acquired.R.rows()) &&
               detail::matrixExactlyEqual(observations.R, acquired.R) &&
               detail::matrixExactlyEqual(observations.G, acquired.G) &&
               posterior.matches(model.currentLaplacePosteriorStamp());
    }

    const GaussianProcessRegression* owner;
    const LikGaussian* likelihood;
    LaplacePosteriorStamp posterior;
    std::uint64_t factor_epoch;
    std::uint64_t geometry_noise_revision;
    std::shared_ptr<const ActivePosteriorState> active_posterior;
    UncertaintyMode uncertainty_mode;
    HyperparameterOptimizationMode optimization_mode;
    bool active_refits, hssvd, rff, precision, fitted, decomposed,
        factor_available;
    double output_mean, output_scale, variance_calibration;
    VarianceConvention variance_convention;
    int variance_subset_configurations;
    std::vector<int> variance_subset_forced_ids;
    Observation observations;
    ConvergenceNormType force_norm;
    std::vector<Row> rows;
    SerialFactorSignature factor_identity;
};

bool GaussianProcessRegression::configureModeRefit(
    const Observation& oracle, const Coord& mode, double force_tolerance,
    ConvergenceNormType force_norm)
{
    clearModeRefitHint();
    if (atomic_environment_model_) return false;
    // A rejected active fit releases every parameter. An empty mask lets
    // the automatic identifiability policy hold length scales instead.
    scg_opt_settings.active_parameters =
        fullRefitMask(sexpat_cov_func.get(), lik_gaussian.get());
    double force_error = 0.0, force_sd = 0.0;
    if (mode.rows() != 1 || mode.cols() != oracle.R.cols() ||
        !measureModeRefitTrust(oracle, force_sd, force_error, force_norm)) {
        mode_refit_policy_.reset();
        return false;
    }
    return selectModeRefit(oracle, mode, force_tolerance, force_sd,
                           force_error);
}

bool GaussianProcessRegression::measureModeRefitTrust(
    const Observation& oracle, double& force_sd, double& force_error,
    ConvergenceNormType force_norm)
{
    // A conditional correction uses the fitted MAP posterior independently
    // of the optimizer that estimated its background hyperparameters.
    const bool conditional = active_posterior_refits_ &&
                             uncertainty_mode_ == UncertaintyMode::MAP &&
                             !rff_replaces_exact_;
    const bool supported = conditional ||
                           hyperparameter_optimization_mode_ ==
                               HyperparameterOptimizationMode::SCG ||
                           hyperparameter_optimization_mode_ ==
                               HyperparameterOptimizationMode::RGMIN_SCG ||
                           hyperparameter_optimization_mode_ ==
                               HyperparameterOptimizationMode::RGMIN_OPT ||
                           hyperparameter_optimization_mode_ ==
                               HyperparameterOptimizationMode::MAP_LBFGS;
    if (!supported || !has_been_optimized_ || !is_decomposed_succesfully ||
        !sexpat_cov_func || sexpat_cov_func->usesManifoldChart() ||
        oracle.R.rows() != 1 || oracle.R.cols() <= 0 || !oracle.R.allFinite() ||
        oracle.G.rows() != 1 || oracle.G.cols() != oracle.R.cols() ||
        !oracle.G.allFinite()) {
        mode_refit_policy_.reset();
        return false;
    }
    Observation prediction;
    prediction.R = oracle.R;
    prediction.E.resize(1, 1);
    prediction.G.resize(1, oracle.R.cols());
    calculatePotentialDispatched(prediction);
    if (prediction.G.rows() != oracle.G.rows() ||
        prediction.G.cols() != oracle.G.cols() || !prediction.G.allFinite()) {
        mode_refit_policy_.reset();
        return false;
    }
    const Eigen::RowVectorXd force_residual = (prediction.G - oracle.G).row(0);
    force_error = gpr::forceNorm(force_residual, force_norm);
    calculateVarianceDispatched(prediction);
    force_sd =
        prediction.G.allFinite() && prediction.G.size() == oracle.G.size()
            ? gpr::forceNorm(prediction.G.row(0).cwiseMax(0.0).cwiseSqrt(),
                             force_norm)
            : std::numeric_limits<double>::infinity();
    return std::isfinite(force_sd) && std::isfinite(force_error);
}

GaussianProcessRegression::MeasuredRowVerdict
GaussianProcessRegression::measuredRowsAgreeWithPosterior(
    const Observation& rows, ConvergenceNormType force_norm,
    double* max_force_error, double* max_force_sd, double* evidence_nats,
    double variance_calibration, RefitTrustReport* trust_report)
{
    if (trust_report) trust_report->state_.reset();
    std::vector<RefitTrustReport::State::Row> measured_trust;
    double worst_error = 0.0, worst_sd = 0.0;
    if (max_force_error) *max_force_error = worst_error;
    if (max_force_sd) *max_force_sd = worst_sd;
    if (evidence_nats) *evidence_nats = 0.0;
    if (rows.R.rows() <= 0 || rows.G.rows() != rows.R.rows() ||
        rows.G.cols() != rows.R.cols())
        return MeasuredRowVerdict::Unmeasurable;
    // A row contradicts the posterior when the evidence it can add
    // exceeds one nat: under the posterior's own Gaussian a residual of
    // e against a spread of sd is worth at most (e/sd)^2/2 - 1/2 in log
    // likelihood over a model that reproduced it. Any row above one
    // spread used to force a refit, so a 1.5-spread row at 3 meV/A
    // against 2 meV/A (04_cope's dimer, 21 of 25 fits improving the
    // objective by under 0.2 nats) bought a correction fit every phase.
    double evidence = 0.0;
    for (Eigen::Index row = 0; row < rows.R.rows(); ++row) {
        Observation measured;
        measured.R = rows.R.middleRows(row, 1);
        measured.G = rows.G.middleRows(row, 1);
        double row_sd = 0.0, row_error = 0.0;
        if (!measureModeRefitTrust(measured, row_sd, row_error, force_norm))
            return MeasuredRowVerdict::Unmeasurable;
        if (trust_report) measured_trust.push_back({row_sd, row_error});
        // The spread the row is judged against is the one the caller has
        // measured for this posterior: the reported variance times its
        // trial calibration.
        if (std::isfinite(variance_calibration) && variance_calibration > 1.0)
            row_sd *= std::sqrt(variance_calibration);
        worst_error = std::max(worst_error, row_error);
        worst_sd = std::max(worst_sd, row_sd);
        if (row_error > row_sd) {
            const double ratio = row_sd > 0.0
                                     ? row_error / row_sd
                                     : std::numeric_limits<double>::infinity();
            evidence += std::isfinite(ratio)
                            ? 0.5 * (ratio * ratio - 1.0)
                            : std::numeric_limits<double>::infinity();
        }
    }
    if (trust_report)
        trust_report->state_ = std::make_shared<RefitTrustReport::State>(
            *this, rows, force_norm, std::move(measured_trust));
    if (max_force_error) *max_force_error = worst_error;
    if (max_force_sd) *max_force_sd = worst_sd;
    if (evidence_nats) *evidence_nats = evidence;
    if (evidence >= 1.0) {
        // Rows the posterior cannot explain move the marginal likelihood by
        // more than their expected log predictive density: the next fit
        // may land in another basin, and the previous fit's curvature
        // record would steer it. The fit opens cold.
        forgetRgminSessions();
        return MeasuredRowVerdict::Contradicted;
    }
    return MeasuredRowVerdict::Consistent;
}

namespace {
/// True when the correction last selected carries the pullback-metric kernel.
template <typename Evidence>
bool metricCorrectionSelected(const std::vector<Evidence>& evidence)
{
    return std::any_of(
        evidence.begin(), evidence.end(), [](const Evidence& score) {
            return score.selected &&
                   score.kernel.find("metric") != std::string::npos;
        });
}
}  // namespace

bool GaussianProcessRegression::configureMinimumModeRefit(
    const Observation& oracle, double force_tolerance,
    ConvergenceNormType force_norm, const RefitTrustReport* trust_report)
{
    clearModeRefitHint();
    if (atomic_environment_model_) return false;
    scg_opt_settings.active_parameters =
        fullRefitMask(sexpat_cov_func.get(), lik_gaussian.get());
    double force_sd = 0.0, force_error = 0.0;
    if (!active_posterior_refits_ || !(force_tolerance > 0.0) ||
        !std::isfinite(force_tolerance) || oracle.R.rows() <= 0 ||
        oracle.G.rows() != oracle.R.rows() ||
        oracle.G.cols() != oracle.R.cols()) {
        mode_refit_policy_.reset();
        return false;
    }
    const auto* measured_trust =
        trust_report && trust_report->state_ &&
                trust_report->state_->matches(*this, oracle, force_norm)
            ? trust_report->state_.get()
            : nullptr;
    Observation witness;
    double worst_trust = -1.0;
    bool overconfident = false;
    bool full_length_fit = false;
    bool component_contradiction = false;
    // The pullback-metric kernel is a residual component like the others. A
    // correction that carries it, or a model that admits no other, is
    // refitted on every row acquired since the background fit: a full fit
    // of the pair background would return those rows to the pair kernel and
    // leave the metric kernel one acquired row at a time.
    const bool metric_component =
        metric_kernel_chart_ != MetricKernelChart::Off;
    const bool metric_owns_refit =
        metric_component &&
        (metric_kernel_only_ ||
         (active_posterior_ &&
          metricCorrectionSelected(active_kernel_evidence_)));
    for (Eigen::Index row = 0; row < oracle.R.rows(); ++row) {
        Observation measured;
        measured.R = oracle.R.middleRows(row, 1);
        measured.G = oracle.G.middleRows(row, 1);
        double row_sd = 0.0, row_error = 0.0;
        bool eligible = true;
        if (measured_trust) {
            const auto& row_trust = measured_trust->rows[row];
            row_sd = row_trust.force_sd;
            row_error = row_trust.force_error;
        } else {
            eligible =
                measureModeRefitTrust(measured, row_sd, row_error, force_norm);
        }
        if (!eligible) {
            if (report_level >= 1)
                log_man << "Minimum-mode refit: full fit, acquired row " << row
                        << "/" << oracle.R.rows() << ", eligible " << eligible
                        << ", fitted " << has_been_optimized_ << ", decomposed "
                        << is_decomposed_succesfully << ", force uncertainty "
                        << row_sd << ", measured force error " << row_error
                        << "\n";
            mode_refit_policy_.reset();
            return false;
        }
        full_length_fit = full_length_fit || row_sd >= force_tolerance;
        component_contradiction =
            component_contradiction ||
            ((environment_residuals_ || additive_pair_residuals_ ||
              metric_component) &&
             row_error > row_sd);
        overconfident = overconfident || row_error >= force_tolerance;
        // A measured force error at the tolerance is evidence against the
        // surrogate's hyperparameters: the next full fit's anneal stage.
        if (row_error >= force_tolerance) surrogate_contradicted_ = true;
        force_sd = std::max(force_sd, row_sd);
        force_error = std::max(force_error, row_error);
        const double trust = std::max(row_sd, row_error);
        if (trust > worst_trust) {
            worst_trust = trust;
            witness = std::move(measured);
        }
    }
    if (metric_owns_refit) {
        // Rows the posterior did not resolve go to the metric correction:
        // its parameters are fitted again on the whole acquired suffix,
        // warm-started from the previous fit. Every other verdict below
        // ends in a full fit of the pair background, which would absorb
        // the suffix and discard the correction.
        residual_model_refit_ = true;
        if (report_level >= 1)
            log_man << "Minimum-mode refit: metric correction refit, "
                       "acquired rows "
                    << oracle.R.rows() << ", force uncertainty " << force_sd
                    << ", measured force error " << force_error << "\n";
        mode_refit_policy_.reset();
        return false;
    }
    if (active_posterior_ && overconfident) {
        // The measured contradiction is against the combined posterior.
        // Refitting only its conditional correction keeps the background
        // fixed at its anchors and cannot reassess that part of the model.
        mode_refit_policy_.reset();
        if (report_level >= 1)
            log_man << "Minimum-mode refit: full fit of contradicted combined "
                       "posterior, force uncertainty "
                    << force_sd << ", measured force error " << force_error
                    << "\n";
        return false;
    }
    if (full_length_fit) {
        // Any acquired contradiction can require a richer kernel, even
        // when another acquired row has high, calibrated uncertainty.
        // All residual length scales vary; candidate evidence decides
        // whether to retain the background and adopt the correction.
        residual_model_refit_ = component_contradiction;
        if (report_level >= 1)
            log_man << "Minimum-mode refit: "
                    << (residual_model_refit_ ? "residual model fit"
                                              : "full fit")
                    << ", acquired rows " << oracle.R.rows()
                    << ", force uncertainty " << force_sd
                    << ", measured force error " << force_error << "\n";
        mode_refit_policy_.reset();
        return false;
    }
    if (overconfident) {
        residual_model_refit_ = true;
        if (report_level >= 1)
            log_man << "Residual model refit: " << oracle.R.rows()
                    << " measured rows, force uncertainty " << force_sd
                    << ", measured force error " << force_error
                    << ", residual variance from the sparse posterior ("
                    << last_residual_inducing_count_ << " inducing of "
                    << last_residual_configuration_count_
                    << " configurations in the last fit, exact per "
                       "configuration)\n";
        mode_refit_policy_.reset();
        return false;
    }
    const Eigen::Index dof = oracle.R.cols();
    EigenMatrix hessian;
    PreparedHssvdHessianVector prepared;
    if (prepareMeanHessianVectorHssvd(witness.R, prepared)) {
        if (!applyMeanHessianBlockHssvd(
                prepared, EigenMatrix::Identity(dof, dof), hessian)) {
            // The prepared block owns the curvature. A failed apply is a
            // refusal: the exact kernel and the stencil are not matrices
            // this refit may diagonalize.
            mode_refit_policy_.reset();
            return false;
        }
    } else {
        hessian.resize(dof, dof);
        const auto mean_hessian = prepareMeanHessian(witness.R);
        if (!mean_hessian) {
            mode_refit_policy_.reset();
            return false;
        }
        for (Eigen::Index column = 0; column < dof; ++column) {
            Eigen::VectorXd action;
            if (!mean_hessian(Eigen::VectorXd::Unit(dof, column), action)) {
                mode_refit_policy_.reset();
                return false;
            }
            hessian.col(column) = action;
        }
    }
    hessian = 0.5 * (hessian + hessian.transpose()).eval();
    Eigen::SelfAdjointEigenSolver<EigenMatrix> modes(hessian);
    if (modes.info() != Eigen::Success || !modes.eigenvalues().allFinite() ||
        modes.eigenvalues()(0) >=
            -std::sqrt(std::numeric_limits<double>::epsilon()) *
                hessian.norm()) {
        mode_refit_policy_.reset();
        return false;
    }
    const Coord mode = modes.eigenvectors().col(0).transpose();
    return selectModeRefit(witness, mode, force_tolerance, force_sd,
                           force_error);
}

bool GaussianProcessRegression::selectModeRefit(const Observation& oracle,
                                                const Coord& mode,
                                                double force_tolerance,
                                                double force_sd,
                                                double force_error)
{
    const auto& lengths = sexpat_cov_func->getLengthScaleRef();
    const auto active = mode_refit_policy_.select(
        oracle.R, atoms_config, lengths, mode.transpose(), force_sd,
        force_error, force_tolerance,
        /*require_parameter_reduction=*/!active_posterior_refits_);
    if (active.empty()) {
        const bool metric_component =
            metric_kernel_chart_ != MetricKernelChart::Off;
        // A retained metric correction is refitted on its suffix; without
        // this a full fit would discard it here.
        const bool metric_owns_refit =
            metric_component &&
            (metric_kernel_only_ ||
             (active_posterior_ &&
              metricCorrectionSelected(active_kernel_evidence_)));
        residual_model_refit_ =
            active_posterior_refits_ && std::isfinite(force_tolerance) &&
            force_tolerance > 0.0 && std::isfinite(force_sd) &&
            std::isfinite(force_error) &&
            (metric_owns_refit ||
             (!active_posterior_ &&
              ((force_sd < force_tolerance && force_error >= force_tolerance) ||
               ((environment_residuals_ || additive_pair_residuals_ ||
                 metric_component) &&
                force_error > force_sd))));
        if (report_level >= 1) {
            log_man << "Mode refit: full length scales, "
                    << "force uncertainty " << force_sd
                    << ", measured force error " << force_error << "\n";
        }
        return false;
    }
    if (active_posterior_refits_) {
        active_refit_lengths_ = active;
        if (report_level >= 1)
            log_man << "Mode refit: retained full posterior with "
                    << std::count(active.begin(), active.end(), true) << "/"
                    << active.size() << " active correction lengths.\n";
        return true;
    }
    auto& mask = scg_opt_settings.active_parameters;
    mask.assign(1 + active.size() +
                    (lik_gaussian && lik_gaussian->getOptimizeSigma2() ? 1 : 0),
                true);
    std::copy(active.begin(), active.end(), mask.begin() + 1);
    if (report_level >= 1) {
        log_man << "Mode refit: active length scales "
                << std::count(active.begin(), active.end(), true) << "/"
                << active.size() << ", force uncertainty " << force_sd
                << ", measured force error " << force_error << "\n";
    }
    return true;
}

Eigen::VectorXd GaussianProcessRegression::performHyperparameterOptimization(
    const Observation& opt_observation)
{
    if (nlmlHessianVectorCurvatureRequested() &&
        !exactNlmlHessianVectorAvailable()) {
        noteNlmlHessianVectorFallback(
            "this fit",
            "the objective has no exact NLML Hessian-vector product");
    }
    if (const char* path = std::getenv("GPR_TRAINING_AUDIT")) {
        // Audit ownership follows the model's communicator, including
        // fits that have not configured a distributed factorization grid.
        if (backend().mpi().rank == 0) {
            std::ofstream audit(path, std::ios::app);
            if (!audit)
                throw std::runtime_error("cannot open GP training audit");
            audit << std::setprecision(17) << "fit " << opt_observation.R.rows()
                  << ' ' << outputMean() << ' ' << outputScale() << '\n';
            for (Eigen::Index row = 0; row < opt_observation.R.rows(); ++row)
                audit << "row " << row << ' ' << opt_observation.R.row(row)
                      << ' ' << opt_observation.E.data()[row] << ' '
                      << opt_observation.G.row(row) << '\n';
        }
    }
    last_scg_fallback_used_ = false;
    optimizer_state_->last_fallback_rejected = false;
    // Steps the SCG attempt finished before the L-BFGS fallback of the
    // same call. A stall skip does not run SCG, so this stays zero and
    // the reported count is the fallback alone. A later tie-release
    // refit replaces both, because that refit owns the accepted point.
    int scg_steps_before_fallback = 0;
    last_failed_fit_improved_ = false;
    last_objective_frame_scale_ = 1.0;
    last_failed_fit_evaluable_ = true;
    last_fit_gradient_norm_ = std::numeric_limits<double>::quiet_NaN();
    last_fit_configurations_ = static_cast<std::size_t>(
        std::max<Eigen::Index>(0, opt_observation.R.rows()));
    struct OneRefitMask {
        std::vector<bool>& mask;
        ~OneRefitMask()
        {
            mask.clear();
        }
    } one_refit_mask{scg_opt_settings.active_parameters};
    // Rows that all lie within one length scale of each other identify only
    // the ratio of amplitude to length scale: the likelihood is flat along
    // m / l^2 = F^2 and the optimizer runs to the length-scale floor with a
    // vanishing amplitude (14_hydro's supplied-seed dimer: two rows 0.01 A
    // apart, mag2 7e-7 and every length at the 0.02 floor, kept through 39
    // rows by warm starts). Such rows hold the length scales where they are
    // and fit the amplitude and noise; the lengths move once the rows spread
    // past one length scale, the kernel's own support scale. A single row is
    // the limit of that case and is treated alike on request.
    const Eigen::Index fewest_rows = single_row_holds_length_scales_ ? 1 : 2;
    if (scg_opt_settings.active_parameters.empty() && sexpat_cov_func &&
        opt_observation.R.rows() >= fewest_rows &&
        !sexpat_cov_func->usesManifoldChart() &&
        sexpat_cov_func->getLengthScaleRef().size() > 0) {
        FieldMatrixd scores;
        sexpat_cov_func->correlationDistances(
            opt_observation.R, opt_observation.R, atoms_config, scores);
        double farthest = 0.0;
        bool finite = scores.rows() == opt_observation.R.rows();
        for (Eigen::Index i = 0; finite && i < scores.rows(); ++i)
            for (Eigen::Index j = i + 1; j < scores.cols(); ++j) {
                if (!std::isfinite(scores(i, j))) {
                    finite = false;
                    break;
                }
                farthest = std::max(farthest, scores(i, j));
            }
        if (finite && farthest < 1.0) {
            const Eigen::Index lengths =
                sexpat_cov_func->getLengthScaleRef().size();
            auto& mask = scg_opt_settings.active_parameters;
            mask.assign(
                static_cast<std::size_t>(1 + lengths) +
                    (lik_gaussian && lik_gaussian->getOptimizeSigma2() ? 1 : 0),
                true);
            std::fill(mask.begin() + 1, mask.begin() + 1 + lengths, false);
            if (report_level >= 1)
                log_man << "Hyperparameter identifiability: the training rows "
                           "lie within "
                        << farthest
                        << " length scales of each other; holding the length "
                           "scales and fitting the amplitude.\n";
        }
    }
    aux::AuxiliaryFunctionality aux_func;
    Eigen::MatrixXd opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;
    // The fit's block geometry lives for the fit.
    struct FitGeometryLease {
        const GaussianProcessRegression& model;
        ~FitGeometryLease()
        {
            model.releaseFitGeometry();
        }
    } fit_geometry_lease{*this};

    aux_func.assembleMatrixOfRepetitiveCoordinates(opt_observation.R,
                                                   opt_R_matrix, opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(opt_observation,
                                                 opt_energy_and_gradient);
    subtractPriorMeanFromTargets(opt_observation.R, opt_observation.E.size(),
                                 opt_energy_and_gradient);
    Eigen::VectorXd parameters_cf = sexpat_cov_func->combineParameters();
    OptimizationObjectiveFrameGuard objective_guard(*this);
    objective_guard.enter(opt_energy_and_gradient, opt_observation.E.size(),
                          &parameters_cf);
    const OptimizationObjectiveFrame& objective_frame = objective_guard.frame();
    last_objective_frame_scale_ = objective_frame.target_scale;
    const Eigen::Index covariance_parameter_count = parameters_cf.size();
    // Learned likelihood noise: append log(sigma2) AFTER the frame entry
    // so the entry carries frame units (the frame already rescaled the
    // lik sigma2 by 1/target_scale^2, exactly the transform the
    // log-magnitude entry received); leaveOptimizationObjectiveFrame
    // un-shifts it symmetrically and the caller's setParameters applies
    // the physical value.
    if (lik_gaussian && lik_gaussian->getOptimizeSigma2()) {
        const double frame_sigma2 = lik_gaussian->getSigma2();
        if (std::isfinite(frame_sigma2) && frame_sigma2 > 0.0) {
            const Eigen::Index n0 = parameters_cf.size();
            parameters_cf.conservativeResize(n0 + 1);
            parameters_cf(n0) = std::log(frame_sigma2);
        }
    }
    double log_lengthscale_lower = -std::numeric_limits<double>::infinity();
    if (opt_observation.R.rows() > 0 && opt_observation.R.cols() > 0) {
        aux::Distance distance;
        FieldMatrixd dist;
        FieldMatrixd unit_lengthscale(1, 1);
        unit_lengthscale.setConstant(1.0);
        distance.dist_at(opt_observation.R, opt_observation.R, atoms_config,
                         unit_lengthscale, dist);
        if (dist.size() > 0 && dist.allFinite()) {
            const double min_lengthscale =
                lengthscaleProjectionFloor(dist.maxCoeff(), lengthscale_floor_);
            if (std::isfinite(min_lengthscale) && min_lengthscale > 0.0) {
                log_lengthscale_lower = std::log(min_lengthscale);
            }
        }
    }
    const auto project_lengthscales_to_domain = [&](Eigen::VectorXd& theta) {
        if (!std::isfinite(log_lengthscale_lower) || theta.size() <= 1) return;
        const double interior_lower = std::nextafter(
            log_lengthscale_lower, std::numeric_limits<double>::infinity());
        for (Eigen::Index i = 1; i < covariance_parameter_count; ++i) {
            if (!(theta(i) > log_lengthscale_lower)) theta(i) = interior_lower;
        }
    };
    if (std::isfinite(log_lengthscale_lower) &&
        scg_opt_settings.active_parameters.size() ==
            static_cast<std::size_t>(parameters_cf.size())) {
        for (Eigen::Index i = 1; i < covariance_parameter_count; ++i) {
            if (!scg_opt_settings
                     .active_parameters[static_cast<std::size_t>(i)] &&
                !(parameters_cf(i) > log_lengthscale_lower)) {
                scg_opt_settings.active_parameters.clear();
                mode_refit_policy_.reset();
                if (report_level >= 1) {
                    log_man << "A fixed length scale is outside the fitted "
                               "domain; refitting all length scales.\n";
                }
                break;
            }
        }
    }
    const bool ties_active =
        lengthScaleTiesActive(covariance_parameter_count - 1);
    // The mask before the ties: which length scales the data identify.
    // An empty mask means every parameter is fitted; the mask is left as
    // it is, since a non-empty mask also marks the active-subspace refit
    // regime for the code after the fit.
    const std::vector<bool> identifiable_mask =
        scg_opt_settings.active_parameters;
    // Tied members start at their leader's scale; the structure (mask,
    // bounds, priors) is applied once the MAP configuration exists.
    if (ties_active) tieLengthScaleParameters(parameters_cf);
    project_lengthscales_to_domain(parameters_cf);
    Eigen::VectorXd old_parameters_cf = parameters_cf;
    Eigen::VectorXd parameter_lower = Eigen::VectorXd::Constant(
        parameters_cf.size(), -std::numeric_limits<double>::infinity());
    Eigen::VectorXd parameter_upper = -parameter_lower;
    if (std::isfinite(log_lengthscale_lower) &&
        covariance_parameter_count > 1) {
        parameter_lower.segment(1, covariance_parameter_count - 1)
            .setConstant(
                std::nextafter(log_lengthscale_lower,
                               std::numeric_limits<double>::infinity()));
    }
    // The bounds before any parameter is pinned: a released tie member
    // returns to these.
    const Eigen::VectorXd general_lower = parameter_lower;
    const Eigen::VectorXd general_upper = parameter_upper;
    if (scg_opt_settings.active_parameters.size() ==
        static_cast<std::size_t>(parameters_cf.size())) {
        for (Eigen::Index i = 0; i < parameters_cf.size(); ++i) {
            if (!scg_opt_settings
                     .active_parameters[static_cast<std::size_t>(i)]) {
                parameter_lower(i) = parameters_cf(i);
                parameter_upper(i) = parameters_cf(i);
            }
        }
    }

    // Scale-free MAP lengthscale-prior anchor: rho0_k = per-pairtype
    // descriptor std, the same data-derived scale setHyperparameters uses to
    // seed the length scales (see computePairtypeDescriptorScale). Computed
    // once per hyperparameter-optimization call (not per rgmin SCG or L-BFGS
    // probe). Left empty when the descriptor spread is degenerate (no
    // positions, or a pairtype has fewer than two observations); the shared
    // MAP objective then falls back to its raw-unit Student-t prior
    // (MapObjective.h), matching the pre-fix behaviour exactly.
    Eigen::VectorXd lengthscale_rho0;
    computePairtypeDescriptorScale(opt_observation.R, atoms_config,
                                   lengthscale_rho0);
    poolDescriptorScaleByTies(lengthscale_rho0);
    if (ls_seed_chemical_floor_ && lengthscale_rho0.size() > 0 &&
        lengthscale_rho0.size() == atoms_config.n_pt) {
        // The MAP prior anchors each length scale at rho0_k; floor it the
        // way the seed is floored so the prior does not pull a barely
        // moving pair back to its collapsed spread.
        const priors::CovalentBondPrior bond_prior(atoms_config);
        const Eigen::VectorXd chemical =
            bond_prior.lengthScalePerPairtype().cwiseInverse();
        for (Eigen::Index k = 0; k < lengthscale_rho0.size(); ++k) {
            if (std::isfinite(chemical(k)) && chemical(k) > 0.0)
                lengthscale_rho0(k) =
                    std::max(lengthscale_rho0(k), chemical(k));
        }
    }

    // A pair type the population prior has seen is anchored at the
    // campaign's location for its element pair (after the tie pooling: the
    // members of a group share the element pair and so the anchor).
    if (!population_prior_.empty() && atoms_config.n_pt > 0) {
        const auto entries = population_prior_.perPairtype(atoms_config);
        // Without a descriptor scale (too few rows per pair type) the
        // population still anchors the types it has seen; the others fall
        // back per index as before.
        if (lengthscale_rho0.size() != atoms_config.n_pt)
            lengthscale_rho0 = Eigen::VectorXd::Constant(
                atoms_config.n_pt, std::numeric_limits<double>::quiet_NaN());
        for (Eigen::Index k = 0; k < lengthscale_rho0.size(); ++k) {
            const auto* entry = entries[static_cast<std::size_t>(k)];
            if (entry != nullptr)
                lengthscale_rho0(k) = std::exp(entry->log_length_mu);
        }
    }

    // The coordinate box excludes collapsed length scales without adding a
    // reciprocal barrier to the MAP objective. The half-Student-t prior
    // supplies smooth regularisation inside the domain.
    scg_opt_settings.use_tail_lower_barrier = false;
    scg_opt_settings.tail_lower_barrier =
        -std::numeric_limits<double>::infinity();

    // Refresh configured MAP prior parameters from the live SexpatCF hierarchy
    // when the opt-in flags are set (default off keeps weakly-informative
    // half-Cauchy / Student-t defaults identical to the built-in MAP priors).
    if (sexpat_cov_func != nullptr) {
        scg_opt_settings.map_use_lognormal_magn_prior =
            sexpat_cov_func->useLogNormalMagnPrior();
        if (scg_opt_settings.map_use_lognormal_magn_prior) {
            const PriorBase magn_p =
                sexpat_cov_func->getPriorParametersLogNormal();
            scg_opt_settings.map_magn_prior_mu = magn_p.getMu();
            scg_opt_settings.map_magn_prior_s2 = magn_p.getS2();
            scg_opt_settings.map_magn_prior_nu = magn_p.getNu();
        } else if (scg_opt_settings.map_use_configured_magn_prior) {
            const PriorBase magn_p = sexpat_cov_func->getPriorParametersSqrtt();
            scg_opt_settings.map_magn_prior_mu = magn_p.getMu();
            scg_opt_settings.map_magn_prior_s2 = magn_p.getS2();
            scg_opt_settings.map_magn_prior_nu = magn_p.getNu();
        }
        if (scg_opt_settings.map_use_configured_lengthscale_prior) {
            const PriorBase ls_p =
                sexpat_cov_func->getPriorParametersGaussian();
            scg_opt_settings.map_lengthscale_prior_mu = ls_p.getMu();
            scg_opt_settings.map_lengthscale_prior_s2 = ls_p.getS2();
            scg_opt_settings.map_lengthscale_prior_nu = ls_p.getNu();
        }
    }

    auto optimizer_settings = scg_opt_settings;
    // Collective fits share one parameter sequence. Its trace belongs to
    // the model communicator's root, independently of the process count.
    if (backend().mpi().rank != 0) optimizer_settings.common.report_level = 0;
    std::visit(
        [&](auto& opt) {
            using OptType = std::decay_t<decltype(opt)>;
            if constexpr (kIsScgLike<OptType>) {
                auto settings = optimizer_settings;
                opt.setAlgorithmSettings(settings);
            }
#ifdef USE_CERES
            else if constexpr (std::is_same_v<OptType, funcmin::Ceres>) {
                opt.setAlgorithmSettings(ceres_opt_settings);
            }
#endif
        },
        optimizer_state_->optimizer);

    if (this->report_level >= 2) {
        log_man << "Starting optimization with " << opt_R_matrix.rows()
                << " data points.\n";
        if (scg_opt_settings.use_tail_lower_barrier) {
            log_man << "Lengthscale lower barrier at exp("
                    << scg_opt_settings.tail_lower_barrier
                    << ") = " << std::exp(scg_opt_settings.tail_lower_barrier)
                    << "\n";
        }
    }

    double initial_strength = 1e-4;
    double growth_factor = 1e-3;
    double current_barrier_strength =
        initial_strength +
        growth_factor * gpr::coord::numPoints(opt_observation.R);
    auto start = std::chrono::steady_clock::now();

    // Per-outer-iter training-kernel geometry handle. Built once here and
    // owned by a lexical objective holder so the inner-iter K assembly skips
    // dist_at + per-pair derivative recompute and applies theta to the
    // per-block unit-lengthscale geometry. The live evaluateEnergyAndGradient
    // callback handles inputs without a geometry representation, keeping
    // dispatch at the driver level.
    TrainingKernelGeometry training_geom;
    const bool training_geom_ready =
        canUseTrainingGeometryObjective() && use_training_geometry_handle_ &&
        prepareTrainingKernelGeometry(opt_R_matrix, opt_R_indices,
                                      training_geom, /*reused=*/true);
    const bool using_loo_objective =
        hyperparameter_objective_mode_ == HyperparameterObjectiveMode::LOO;
    // Unlike LOO, LOCAL_LOO does not need the training geometry handle
    // (every held-out geometry gets its own small dense solve), so it is
    // deliberately NOT part of the training_geom_ready hard-failure guard
    // below. It still needs to be excluded from the stationarity-skip
    // secant cache further down: that branch calls
    // evaluateEnergyAndGradientFromGeometry / evaluateEnergyAndGradient
    // directly rather than through this dispatch struct, and (for the
    // training_geom_ready path) the *FromGeometry variant is the NLML
    // one -- routing LOCAL_LOO through it there would silently cache a
    // secant built from the WRONG objective.
    const bool using_local_loo_objective =
        hyperparameter_objective_mode_ ==
        HyperparameterObjectiveMode::LOCAL_LOO;
    if (using_loo_objective && !training_geom_ready) {
        if (report_level >= 1) {
            log_man << "LOO hyperparameter objective requires the training "
                       "geometry handle.\n";
        }
        failedOptimizer = true;
        // No objective can be evaluated: the all-rows fit is the only
        // remaining estimator.
        last_failed_fit_evaluable_ = false;
        objective_guard.leave(&parameters_cf);
        return old_parameters_cf;
    }

    // Learned log(sigma2) is appended after the covariance parameters.
    // The signal anchor and the length-scale prior must not treat it as
    // another length scale.
    const Eigen::VectorXd kernel_parameters =
        parameters_cf.head(covariance_parameter_count);
    funcmin::MapObjectiveConfig map_objective_config =
        funcmin::makeMapObjectiveConfig(
            opt_R_matrix, opt_energy_and_gradient, kernel_parameters,
            current_barrier_strength, lengthscale_rho0, scg_opt_settings,
            hyperparameter_optimization_mode_ !=
                HyperparameterOptimizationMode::MAP_LBFGS);
    map_objective_config.lengthscale_count =
        std::max<Eigen::Index>(covariance_parameter_count - 1, 0);
    if (unregularized_marginal_likelihood_) {
        map_objective_config.barrier_strength = 0.0;
        map_objective_config.weight_mode = MapPriorWeightMode::Annealed;
        map_objective_config.use_magn_ceiling = false;
        map_objective_config.use_tail_lower_barrier = false;
        map_objective_config.use_configured_magn_prior = false;
        map_objective_config.use_lognormal_magn_prior = false;
        map_objective_config.use_configured_lengthscale_prior = false;
    }
    if (usesClassicJointEnergyForcePrior(model_profile_)) {
        // The model objective includes its complete log-parameter prior.
        // Optimizers preserve that density and the supplied parameter box.
        map_objective_config.barrier_strength = 0.0;
        map_objective_config.weight_mode = MapPriorWeightMode::Annealed;
        map_objective_config.use_magn_ceiling = false;
        map_objective_config.use_tail_lower_barrier = false;
    }
    map_objective_config.parameter_lower = parameter_lower;
    map_objective_config.parameter_upper = parameter_upper;
    // The tie structure: the leader of each group is its one parameter,
    // with the group's single prior; a member has no prior of its own and
    // keeps the general bounds and its place in the mask: the wrapped
    // objective gives it no gradient, so the optimizer never moves it,
    // while a masked-out member would lose its share of the group sum and
    // a degenerate box would stop the bounded optimizer short. Reapplied
    // when the review changes the structure.
    auto refresh_tie_structure = [&]() {
        if (!ties_active) return;
        const auto& ties = length_scale_ties_;
        // The mask is not touched: a member stays in it, since the
        // objective zeroes the gradient of a masked parameter before the
        // reduction sums a group; the member is held by its zero reduced
        // gradient instead.
        const bool masked = identifiable_mask.size() ==
                            static_cast<std::size_t>(parameters_cf.size());
        map_objective_config.prior_weight =
            Eigen::VectorXd::Ones(parameters_cf.size());
        for (Index_t t = 0; t < ties.count(); ++t) {
            const Eigen::Index i = 1 + t;
            const auto index = static_cast<std::size_t>(i);
            const bool leader = ties.leader[static_cast<std::size_t>(t)] == t;
            const bool identified = !masked || identifiable_mask[index];
            map_objective_config.prior_weight(i) = leader ? 1.0 : 0.0;
            if (!leader || identified) {
                parameter_lower(i) = general_lower(i);
                parameter_upper(i) = general_upper(i);
            } else {
                parameter_lower(i) = parameters_cf(i);
                parameter_upper(i) = parameters_cf(i);
            }
        }
        map_objective_config.parameter_lower = parameter_lower;
        map_objective_config.parameter_upper = parameter_upper;
    };
    refresh_tie_structure();
    funcmin::restoreMapAmplitudeFeasibility(parameters_cf,
                                            map_objective_config);
    // Log-parameter proposals use the configured prior's width. Unit width
    // is the factor-e scale of a log parameter without a configured prior.
    const double prior_s2 =
        scg_opt_settings.map_use_configured_lengthscale_prior
            ? scg_opt_settings.map_lengthscale_prior_s2
            : (sexpat_cov_func != nullptr
                   ? sexpat_cov_func->getPriorParametersGaussian().getS2()
                   : 0.0);
    const double parameter_search_halfwidth =
        std::isfinite(prior_s2) && prior_s2 > 0.0 ? std::sqrt(prior_s2) : 1.0;
    auto run_map_optimizer = [&](auto& optimizer, auto& objective,
                                 auto callback) {
        // The selected optimizer is rgmin. A stall falls back to rgmin L-BFGS.
        using Optimizer = std::decay_t<decltype(optimizer)>;
        // Each attempt reports its own SCG steps plus, when it falls
        // back, that fallback. A previous attempt's latch must not
        // attribute its L-BFGS steps to a later SCG-only refit.
        last_scg_fallback_used_ = false;
        optimizer_state_->last_fallback_rejected = false;
        scg_steps_before_fallback = 0;
        if constexpr (std::is_same_v<Optimizer, funcmin::RgminOpt>) {
            optimizer.setBox(parameter_lower, parameter_upper);
            optimizer.setPersistentSession(rgmin_warm_start_);
            optimizer.setInitialLogMove(rgmin_initial_log_move_);
            optimizer.setInitialLogMoveWholeSession(
                rgmin_initial_log_move_whole_session_);
        }
        const Eigen::VectorXd initial_parameters = parameters_cf;
        const int objective_count_before = PhaseTimers::objective_count;
        std::size_t rgmin_logical_work = 0;
        std::size_t rgmin_physical_work = 0;
        const auto retain_feasible_improvement = [&](bool failed) {
            // Diagnostics measure executed work. The anneal budget follows
            // the single-entry request policy for the local rgmin fit.
            last_fit_evaluations_ = static_cast<std::size_t>(std::max(
                0, PhaseTimers::objective_count - objective_count_before));
            last_fit_budget_evaluations_ =
                last_fit_evaluations_ -
                std::min(last_fit_evaluations_, rgmin_physical_work) +
                rgmin_logical_work;
            if (failed) surrogate_contradicted_ = true;
            if (scg_opt_settings.common.check_derivative &&
                parameters_cf.allFinite()) {
                const Eigen::VectorXd theta = parameters_cf;
                struct ObjectiveSample {
                    double raw_value = 0.0;
                    double map_value = 0.0;
                    Eigen::VectorXd raw_gradient;
                    Eigen::VectorXd map_gradient;
                };
                const auto sample = [&](const Eigen::VectorXd& point) {
                    ObjectiveSample result;
                    result.raw_gradient.resize(point.size());
                    EnergyAndGradient eg(result.raw_value, result.raw_gradient);
                    (objective.*callback)(point, opt_R_matrix, opt_R_indices,
                                          opt_energy_and_gradient, eg);
                    result.map_value = result.raw_value;
                    result.map_gradient = result.raw_gradient;
                    funcmin::applyMapPenalty(point, map_objective_config,
                                             result.map_value,
                                             &result.map_gradient);
                    return result;
                };
                const auto center = sample(theta);
                EigenMatrix audit_factor;
                if (!use_correction_ && !principled_nugget_ &&
                    hyperparameter_objective_mode_ ==
                        HyperparameterObjectiveMode::NLML) {
#ifdef GPR_LINALG_SCALAPACK
                    auto& state = backend().distributed();
                    if (state.has_cached_L() &&
                        state.cached_n() == opt_energy_and_gradient.size())
                        audit_factor = state.gather(
                            state.cached_L(), state.cached_L_desc(),
                            state.cached_n(), state.cached_n(), true);
#else
                    audit_factor = L;
#endif
                }
                Eigen::VectorXd audit_upper = parameter_upper;
                if (map_objective_config.use_magn_ceiling)
                    audit_upper(0) =
                        std::min(audit_upper(0),
                                 map_objective_config.max_log_magnSigma2);
                bool audit_root = true;
#ifdef GPR_LINALG_SCALAPACK
                audit_root = backend().distributed().is_root();
#endif
                if (audit_root && !use_correction_ && !principled_nugget_ &&
                    hyperparameter_objective_mode_ ==
                        HyperparameterObjectiveMode::NLML) {
                    EigenMatrix covariance;
                    const bool cached_objective =
                        hssvdObjectiveStampMatches() &&
                        hssvd_objective_trace_via_cholesky_ &&
                        hssvd_objective_pending_covariance_.rows() ==
                            opt_energy_and_gradient.size();
                    if (cached_objective) {
                        covariance = hssvd_objective_pending_covariance_;
                        if (!hssvd_objective_pending_permutation_.perm.empty())
                            covariance = gpr::unpermuteSymmetricMatrix(
                                covariance,
                                hssvd_objective_pending_permutation_);
                    } else {
                        evaluateTrainingCovarianceMatrix(
                            opt_R_matrix, opt_R_indices, covariance, true);
                        covariance.diagonal().array() += jitter_sigma2;
                    }
                    log_man << "GP objective snapshot covariance: "
                            << (cached_objective ? "active objective cache"
                                                 : "independent assembly")
                            << "\n";
                    const double noise =
                        lik_gaussian->getSigma2() + jitter_sigma2;
                    const double constant = const_cov_fun->getConstSigma2();
                    const double prior = -const_cov_fun->calculateLogPrior() -
                                         sexpat_cov_func->calculateLogPrior() -
                                         lik_gaussian->evaluateLogPrior();
                    const FieldMatrixd prior_gradient =
                        sexpat_cov_func->calculateLogPriorGradient();
                    const double prior_amplitude_gradient =
                        prior_gradient.size() ? -prior_gradient(0, 0) : 0.0;
                    const std::uint64_t sizes[] = {
                        static_cast<std::uint64_t>(covariance.rows()),
                        static_cast<std::uint64_t>(opt_observation.E.size())};
                    const double metadata[] = {noise,
                                               constant,
                                               center.raw_value,
                                               prior,
                                               center.raw_gradient(0),
                                               prior_amplitude_gradient};
                    std::ofstream snapshot("gp-map-objective.bin",
                                           std::ios::binary);
                    snapshot.write(reinterpret_cast<const char*>(sizes),
                                   sizeof(sizes));
                    snapshot.write(reinterpret_cast<const char*>(metadata),
                                   sizeof(metadata));
                    snapshot.write(
                        reinterpret_cast<const char*>(covariance.data()),
                        covariance.size() * sizeof(double));
                    snapshot.write(
                        reinterpret_cast<const char*>(
                            opt_energy_and_gradient.data()),
                        opt_energy_and_gradient.size() * sizeof(double));
                    if (!snapshot)
                        throw std::runtime_error(
                            "cannot write GP objective covariance snapshot");
                    if (cached_objective &&
                        audit_factor.rows() == covariance.rows() &&
                        b.size() == covariance.rows() &&
                        hssvd_objective_alpha_.size() == covariance.rows()) {
                        audit_factor
                            .template triangularView<Eigen::StrictlyUpper>()
                            .setZero();
                        std::vector<std::int64_t> permutation(
                            covariance.rows());
                        for (Eigen::Index i = 0; i < covariance.rows(); ++i)
                            permutation[i] = hasTrainingPermutation()
                                                 ? training_permutation_.perm[i]
                                                 : i;
                        const std::uint64_t factor_header[] = {1, sizes[0]};
                        std::ofstream factor_snapshot("gp-map-factor.bin",
                                                      std::ios::binary);
                        factor_snapshot.write(
                            reinterpret_cast<const char*>(factor_header),
                            sizeof(factor_header));
                        factor_snapshot.write(
                            reinterpret_cast<const char*>(permutation.data()),
                            permutation.size() * sizeof(std::int64_t));
                        for (const auto* matrix: {&audit_factor})
                            factor_snapshot.write(
                                reinterpret_cast<const char*>(matrix->data()),
                                matrix->size() * sizeof(double));
                        for (const auto* vector: {&b, &hssvd_objective_alpha_})
                            factor_snapshot.write(
                                reinterpret_cast<const char*>(vector->data()),
                                vector->size() * sizeof(double));
                        if (!factor_snapshot)
                            throw std::runtime_error(
                                "cannot write GP objective factor snapshot");
                    }
                }
                for (Eigen::Index index = 0; index < theta.size(); ++index) {
                    for (double step: {1e-2, 1e-3, 1e-4, 1e-5, 1e-6}) {
                        Eigen::VectorXd first = theta, second = theta;
                        double c1 = 0.0, c2 = 0.0;
                        const char* stencil = nullptr;
                        if (theta(index) - step >= parameter_lower(index) &&
                            theta(index) + step < audit_upper(index)) {
                            first(index) += step;
                            second(index) -= step;
                            c1 = 1.0;
                            c2 = -1.0;
                            stencil = "central";
                        } else if (theta(index) + 2.0 * step <
                                   audit_upper(index)) {
                            first(index) += step;
                            second(index) += 2.0 * step;
                            c1 = 4.0;
                            c2 = -1.0;
                            stencil = "forward";
                        } else if (theta(index) - 2.0 * step >=
                                   parameter_lower(index)) {
                            first(index) -= step;
                            second(index) -= 2.0 * step;
                            c1 = -4.0;
                            c2 = 1.0;
                            stencil = "backward";
                        } else {
                            continue;
                        }
                        const auto a = sample(first), b = sample(second);
                        const double derivative =
                            (c1 * (a.map_value - center.map_value) +
                             c2 * (b.map_value - center.map_value)) /
                            (2.0 * step);
                        const double raw_derivative =
                            (c1 * (a.raw_value - center.raw_value) +
                             c2 * (b.raw_value - center.raw_value)) /
                            (2.0 * step);
                        std::fprintf(
                            stderr,
                            "[map-gradient] index=%lld step=%.17g "
                            "stencil=%s theta=%.17g value=%.17g "
                            "gradient=%.17g derivative=%.17g "
                            "raw_gradient=%.17g raw_derivative=%.17g\n",
                            static_cast<long long>(index), step, stencil,
                            theta(index), center.map_value,
                            center.map_gradient(index), derivative,
                            center.raw_gradient(index), raw_derivative);
                    }
                }
                // Restore the covariance and objective caches at the fitted
                // parameters so diagnostics preserve the model state.
                const auto repeated = sample(theta);
                if (audit_root)
                    std::fprintf(
                        stderr,
                        "[map-gradient-repeat] value_delta=%.17g "
                        "gradient_delta=%.17g\n",
                        repeated.raw_value - center.raw_value,
                        (repeated.raw_gradient - center.raw_gradient).norm());
            }
            if (!failed) return failed;
            const auto objective_value = [&](const Eigen::VectorXd& theta) {
                double value = 0.0;
                Eigen::VectorXd gradient(theta.size());
                EnergyAndGradient result(value, gradient);
                (objective.*callback)(theta, opt_R_matrix, opt_R_indices,
                                      opt_energy_and_gradient, result);
                funcmin::applyMapPenalty(theta, map_objective_config, value,
                                         &gradient);
                return gradient.allFinite() && std::isfinite(value)
                           ? value
                           : std::numeric_limits<double>::infinity();
            };
            // With no feasible fitted point the input theta is the only
            // candidate; probe it to record whether the marginal likelihood
            // is non-finite there, and when subset_failure_escalation_ is off
            // also record whether the penalized objective is evaluable.
            const auto note_input_evaluability = [&]() {
                double value = 0.0;
                Eigen::VectorXd gradient(initial_parameters.size());
                EnergyAndGradient result(value, gradient);
                (objective.*callback)(initial_parameters, opt_R_matrix,
                                      opt_R_indices, opt_energy_and_gradient,
                                      result);
                if (!std::isfinite(value))
                    optimizer_state_->last_input_marginal_likelihood_nonfinite =
                        true;
                funcmin::applyMapPenalty(
                    initial_parameters, map_objective_config, value, &gradient);
                if (!subset_failure_escalation_)
                    last_failed_fit_evaluable_ = std::isfinite(value);
            };
            if (!parameters_cf.allFinite()) {
                note_input_evaluability();
                return failed;
            }
            project_lengthscales_to_domain(parameters_cf);
            const double fitted_value = objective_value(parameters_cf);
            if (!std::isfinite(fitted_value)) {
                note_input_evaluability();
                return failed;
            }
            const double initial_value = objective_value(initial_parameters);
            last_failed_fit_improved_ = fitted_value < initial_value;
            if (last_failed_fit_improved_ && report_level >= 1) {
                log_man << "Feasible MAP objective decrease: " << initial_value
                        << " -> " << fitted_value << ".\n";
            }
            return failed;
        };
#ifdef USE_ANNEAL
        // The global stage: on the first fit and every anneal_every_-th
        // fit after it, anneal's box ensemble searches the box around the
        // warm start and hands its best point to the local optimizer.
        // A restricted fit (an amplitude-only or active-subspace refit)
        // is not a search over the box: only a fit of every parameter
        // counts and runs the stage.
        const bool full_fit =
            scg_opt_settings.active_parameters.empty() ||
            std::all_of(scg_opt_settings.active_parameters.begin(),
                        scg_opt_settings.active_parameters.end(),
                        [](bool active) { return active; });
        if (anneal_enabled_ && full_fit)
            last_anneal_stage_.fits = ++anneal_fit_counter_;
        const bool stage_due =
            anneal_enabled_ && full_fit &&
            (anneal_every_ > 0
                 ? (anneal_fit_counter_ - 1) % anneal_every_ == 0
                 : anneal_fit_counter_ == 1 || surrogate_contradicted_);
        if (stage_due) {
            surrogate_contradicted_ = false;
            funcmin::AnnealStageSettings stage;
            Eigen::VectorXd anneal_lower = parameter_lower;
            Eigen::VectorXd anneal_upper = parameter_upper;
            if (ties_active) {
                // Only leaders parameterize the tied objective. Pinning its
                // redundant storage coordinates keeps the ensemble's box
                // distance and proposals in the independent subspace.
                for (Index_t t = 0; t < length_scale_ties_.count(); ++t) {
                    if (length_scale_ties_.leader[t] == t) continue;
                    anneal_lower(1 + t) = parameters_cf(1 + t);
                    anneal_upper(1 + t) = parameters_cf(1 + t);
                }
            }
            const auto independent_parameters = static_cast<std::size_t>(
                (anneal_lower.array() < anneal_upper.array()).count());
            // The last local fit's work, with one opening evaluation and
            // one per independent parameter as the automatic minimum.
            stage.budget = anneal_budget_ > 0
                               ? anneal_budget_
                               : std::max(last_fit_budget_evaluations_,
                                          independent_parameters + 1);
            stage.replicas = anneal_replicas_;
            // The box: the length-scale prior's scale either way from the
            // warm start; a factor e when no prior scale is configured.
            stage.box_halfwidth = parameter_search_halfwidth;
            last_anneal_stage_.budget = stage.budget;
            last_anneal_stage_.box_halfwidth = stage.box_halfwidth;
            // The counter was advanced above: the first stage runs
            // with seed + 1, each later one with its own fit number.
            stage.seed = anneal_seed_ + anneal_fit_counter_;
            const auto report = funcmin::annealMapStage(
                opt_R_matrix, opt_R_indices, opt_energy_and_gradient,
                parameters_cf, objective, callback, map_objective_config,
                anneal_lower, anneal_upper, stage,
                optimizer_settings.common.report_level);
            last_anneal_stage_.ran = report.ran;
            last_anneal_stage_.failed = report.failed;
            last_anneal_stage_.improved = report.improved;
            // The stage's point is another basin: the previous fit's
            // quasi-Newton memory does not describe it.
            if (report.improved) forgetRgminSessions();
            last_anneal_stage_.start_value = report.start_value;
            last_anneal_stage_.value = report.value;
            last_anneal_stage_.evaluations = report.evaluations;
            last_anneal_stage_.gradients = report.gradients;
            last_anneal_stage_.hops = report.hops;
            if (report.ran) ++last_anneal_stage_.runs;
            if (report_level >= 1 && report.ran) {
                log_man << "Anneal stage: objective " << report.start_value
                        << " -> " << report.value << " in "
                        << report.evaluations << " evaluations, "
                        << report.gradients << " gradients, " << report.hops
                        << " hops"
                        << (report.improved ? "; the local fit starts there"
                                            : "; the warm start stands")
                        << ".\n";
            }
        }
#endif
        // The unchanged-subset skip may hold only a fit that met the
        // gradient tolerance: a step-size exit is not stationarity. Every
        // fit that ends without failing, including the rgmin retry after a
        // stalled SCG, reports the MAP gradient norm at its parameters.
        auto record_fit_gradient = [&]() {
            if (!skip_unchanged_subset_fit_ || !parameters_cf.allFinite())
                return;
            double value = 0.0;
            Eigen::VectorXd gradient(parameters_cf.size());
            EnergyAndGradient result(value, gradient);
            (objective.*callback)(parameters_cf, opt_R_matrix, opt_R_indices,
                                  opt_energy_and_gradient, result);
            funcmin::applyMapPenalty(parameters_cf, map_objective_config, value,
                                     &gradient);
            funcmin::projectMapGradient(map_objective_config, gradient);
            if (std::isfinite(value) && gradient.allFinite())
                last_fit_gradient_norm_ = gradient.norm();
        };
        // The MAP fit is judged by its gradient. SCG stops on its own step
        // and objective-change test with that gradient orders of magnitude
        // above the tolerance on every outer of a large cell (11_grignard:
        // 0.4 against 0.001, 55 of 53 outers), and the rgmin L-BFGS retry
        // then does the fit. A stall is remembered: from then on the fit
        // starts with L-BFGS and the stalled optimizer is not run again,
        // which removes the wasted half of the refit wall (measured 5.6 s
        // against 13.2 s per outer on 17_oxycope).
        bool rejected_nonimproving_fallback = false;
        auto run_alternative = [&](double gradient_tolerance) {
            rejected_nonimproving_fallback = false;
            optimizer_state_->last_fallback_rejected = false;
            const Eigen::VectorXd scg_point = parameters_cf;
            const bool scg_point_feasible =
                scg_point.allFinite() &&
                (scg_point.array() >= parameter_lower.array()).all() &&
                (scg_point.array() <= parameter_upper.array()).all();
            const auto map_value = [&](const Eigen::VectorXd& point) {
                double value = 0.0;
                Eigen::VectorXd gradient(point.size());
                EnergyAndGradient result(value, gradient);
                (objective.*callback)(point, opt_R_matrix, opt_R_indices,
                                      opt_energy_and_gradient, result);
                funcmin::applyMapPenalty(point, map_objective_config, value,
                                         &gradient);
                return std::isfinite(value)
                           ? value
                           : std::numeric_limits<double>::infinity();
            };
            last_scg_fallback_used_ = true;
            funcmin::RgminOpt& alternative = optimizer_state_->scg_alternative;
            alternative.setPersistentSession(rgmin_warm_start_);
            alternative.setAlgorithmSettings(optimizer_settings);
            alternative.setMethod(RGMIN_LBFGS);
            alternative.setGradTol(gradient_tolerance);
            alternative.setBox(parameter_lower, parameter_upper);
            double lbfgs_opening_value =
                std::numeric_limits<double>::quiet_NaN();
            double lbfgs_last_value = std::numeric_limits<double>::quiet_NaN();
            alternative.optimizeWithObjectiveValues(
                opt_R_matrix, opt_R_indices, opt_energy_and_gradient,
                parameters_cf, callback, objective, current_barrier_strength,
                lengthscale_rho0, &map_objective_config, &lbfgs_opening_value,
                &lbfgs_last_value);
            rgmin_logical_work += alternative.logicalObjectiveWork();
            rgmin_physical_work += alternative.physicalObjectiveWork();
            if (alternative.failedOptim && report_level >= 2) {
                log_man << "Failed rgmin MAP parameters: "
                        << parameters_cf.transpose() << "\n";
            }
            // A dimer search asks to keep L-BFGS only when it lowers the
            // MAP objective by more than the absolute tolerance
            // improvement_tol (1e-3 in objective units, not a ratio). Both
            // values are the ones this fit already computed: scoring them again
            // leaves the factor off the point L-BFGS restored. Only a rejection
            // restores a feasible SCG point and rebuilds the factor there.
            if (optimizer_state_->require_scg_fallback_improvement &&
                !alternative.failedOptim && scg_point_feasible) {
                const double lbfgs_value = lbfgs_last_value;
                const double scg_value = lbfgs_opening_value;
                const bool comparable =
                    std::isfinite(lbfgs_value) && std::isfinite(scg_value);
                const double improvement_tol = 1.0e-3;
                if (comparable &&
                    !(lbfgs_value < scg_value - improvement_tol)) {
                    parameters_cf = scg_point;
                    (void)map_value(parameters_cf);
                    rejected_nonimproving_fallback = true;
                    optimizer_state_->last_fallback_rejected = true;
                    last_scg_fallback_used_ = false;
                }
            }
            if (!alternative.failedOptim && !rejected_nonimproving_fallback) {
                record_fit_gradient();
            }
            return retain_feasible_improvement(alternative.failedOptim ||
                                               rejected_nonimproving_fallback);
        };
        const auto drop_rejected_stall = [&]() {
            if (!rejected_nonimproving_fallback) return;
            scg_stalled_ = false;
            scg_stall_scope_ = {};
        };
        const auto scg_dim = static_cast<std::size_t>(parameters_cf.size());
        const ScgStallScope current_scg_scope{
            scg_dim,
            map_objective_config.active_parameters.empty()
                ? std::vector<bool>(scg_dim, true)
                : map_objective_config.active_parameters,
            hyperparameter_objective_mode_,
            model_profile_,
            unregularized_marginal_likelihood_,
            lik_gaussian != nullptr && lik_gaussian->getOptimizeSigma2(),
            disable_output_normalization_,
            zblPriorMeanActive() && !ffPriorMeanActive(),
            ffPriorMeanActive(),
            secantQuadraticPriorActive(),
            ties_active,
            ties_active ? length_scale_ties_.released : std::vector<bool>{}};
        if constexpr (kUsesScg<Optimizer>) {
            if (scg_stalled_ && scg_stall_scope_ != current_scg_scope) {
                scg_stalled_ = false;
                scg_stall_scope_ = {};
            }
            if (scg_stalled_) {
                const bool failed = run_alternative(
                    std::min(scg_opt_settings.common.tolerance_func,
                             scg_opt_settings.common.tolerance_sol));
                drop_rejected_stall();
                return failed;
            }
        }
        optimizer.optimize(opt_R_matrix, opt_R_indices, opt_energy_and_gradient,
                           parameters_cf, callback, objective,
                           current_barrier_strength, lengthscale_rho0,
                           &map_objective_config);
        if constexpr (kUsesScg<Optimizer>) {
            if (optimizer.hessianVectorFallback) {
                noteNlmlHessianVectorFallback(
                    "the MAP optimizer",
                    "the exact NLML Hessian-vector product was unavailable or "
                    "failed during the fit");
            }
        }
        if constexpr (std::is_same_v<Optimizer, funcmin::RgminOpt>) {
            rgmin_logical_work += optimizer.logicalObjectiveWork();
            rgmin_physical_work += optimizer.physicalObjectiveWork();
        }
        if constexpr (kUsesScg<Optimizer>) {
            const double gradient_tolerance =
                std::min(scg_opt_settings.common.tolerance_func,
                         scg_opt_settings.common.tolerance_sol);
            bool needs_alternative =
                optimizer.failedOptim || !parameters_cf.allFinite() ||
                (parameters_cf.array() < parameter_lower.array()).any() ||
                (parameters_cf.array() > parameter_upper.array()).any();
            if (!needs_alternative) {
                double value = 0.0;
                Eigen::VectorXd gradient(parameters_cf.size());
                EnergyAndGradient result(value, gradient);
                (objective.*callback)(parameters_cf, opt_R_matrix,
                                      opt_R_indices, opt_energy_and_gradient,
                                      result);
                funcmin::applyMapPenalty(parameters_cf, map_objective_config,
                                         value, &gradient);
                funcmin::projectMapGradient(map_objective_config, gradient);
                needs_alternative = !std::isfinite(value) ||
                                    !gradient.allFinite() ||
                                    gradient.norm() > gradient_tolerance;
                if (needs_alternative && report_level >= 1) {
                    log_man << "SCG stopped with MAP gradient norm "
                            << gradient.norm() << " above tolerance "
                            << gradient_tolerance << ".\n";
                }
            }
            if (needs_alternative) {
                // A requested iteration limit does not establish a solver
                // stall or change the optimizer sequence of later fits.
                // The steps SCG already took belong to this fit even
                // though L-BFGS finishes it.
                scg_steps_before_fallback = optimizer.completedIterations;
                if (!optimizer.exhaustedIterationBudget) {
                    scg_stalled_ = true;
                    scg_stall_scope_ = current_scg_scope;
                }
                if (report_level >= 2) {
                    log_man
                        << "MAP input parameters: "
                        << initial_parameters.transpose()
                        << "\nSCG returned parameters: "
                        << parameters_cf.transpose()
                        << "\nMAP lower bounds: " << parameter_lower.transpose()
                        << "\nMAP upper bounds: " << parameter_upper.transpose()
                        << "\n";
                }
                if (report_level >= 1) {
                    log_man << "SCG did not converge; retrying the MAP fit "
                               "with rgmin L-BFGS.\n";
                }
                const bool failed = run_alternative(gradient_tolerance);
                drop_rejected_stall();
                return failed;
            }
        }
        if (!optimizer.failedOptim) record_fit_gradient();
        return retain_feasible_improvement(optimizer.failedOptim);
    };

    auto optimize_objective = [&](auto& objective) {
        using Objective = std::decay_t<decltype(objective)>;
        const auto callback = &Objective::evaluateEnergyAndGradient;
        std::visit(
            [&](auto& optimizer) {
                using Optimizer = std::decay_t<decltype(optimizer)>;
                if constexpr (kIsScgLike<Optimizer>) {
                    failedOptimizer =
                        run_map_optimizer(optimizer, objective, callback);
                } else {
                    optimizer.optimize(opt_R_matrix, opt_R_indices,
                                       opt_energy_and_gradient, parameters_cf,
                                       callback, objective,
                                       current_barrier_strength);
                    failedOptimizer = optimizer.failedOptim;
                    if (failedOptimizer && !subset_failure_escalation_) {
                        double value = 0.0;
                        Eigen::VectorXd gradient(parameters_cf.size());
                        EnergyAndGradient result(value, gradient);
                        (objective.*callback)(parameters_cf, opt_R_matrix,
                                              opt_R_indices,
                                              opt_energy_and_gradient, result);
                        last_failed_fit_evaluable_ =
                            std::isfinite(value) && gradient.allFinite();
                    }
                }
            },
            optimizer_state_->optimizer);
    };
    if (report_level >= 1) {
        log_man << "GP parameter optimizer: "
                << hyperparameterOptimizationModeName()
                << " backend=" << getHyperparameterOptimizerBackend();
        if (ties_active)
            log_man << " tied length scales="
                    << length_scale_ties_.count() -
                           std::count(length_scale_ties_.released.begin(),
                                      length_scale_ties_.released.end(), true);
        log_man << "\n";
    }
    // Release tied length scales on accumulated evidence. Releases are
    // monotone: a released scale stays its own. Each fit screens the tied
    // members by the quadratic model along their own coordinate, g^2/(2h)
    // against the Occam cost of one parameter, half the log of the row
    // count. The curvatures h come from Hutchinson's diagonal estimator
    // (Bekas, Kokiopoulou and Saad 2007): gradient differences along
    // random sign vectors over the candidate coordinates, taken one at a
    // time until every candidate is settled to one standard error or the
    // candidates still ambiguous number no more than the probes spent, at
    // which point those are probed exactly. The screened set is released
    // in a trial refit, the realized change of the negative log marginal
    // likelihood is attributed to the candidates in proportion to their
    // predicted gains, and each candidate's share less the Occam cost
    // feeds its cumulative sum (Page 1954), floored at zero; a candidate
    // whose sum reaches the Occam cost is released, the others return to
    // their groups. Evidence from one subset fit that falls short is thus
    // kept, and a marginal scale is released only once several fits agree.
    auto review_length_scale_ties = [&](auto& objective, auto callback) {
        if (!ties_active || failedOptimizer) return;
        const auto t0 = std::chrono::steady_clock::now();
        auto& ties = length_scale_ties_;
        if (ties.evidence.size() != ties.parent.size())
            ties.evidence.assign(ties.parent.size(), 0.0);
        // The objective's energy carries the covariance function's own
        // prior, whose terms change with the tie structure (a released
        // type gains one); the evidence compares likelihoods, so that
        // prior is added back at the evaluated point.
        const auto evaluate = [&](const Eigen::VectorXd& point, double& nlml,
                                  Eigen::VectorXd& gradient) {
            nlml = 0.0;
            gradient = Eigen::VectorXd::Zero(point.size());
            EnergyAndGradient eg(nlml, gradient);
            (objective.*callback)(point, opt_R_matrix, opt_R_indices,
                                  opt_energy_and_gradient, eg);
            if (sexpat_cov_func != nullptr && std::isfinite(nlml))
                nlml += sexpat_cov_func->calculateLogPrior();
            double penalised = nlml;
            funcmin::applyMapPenalty(point, map_objective_config, penalised,
                                     &gradient);
            return std::isfinite(nlml) && gradient.size() == point.size() &&
                   gradient.allFinite();
        };
        const double occam =
            0.5 * std::log(static_cast<double>(opt_energy_and_gradient.size()));
        double nlml0 = 0.0;
        Eigen::VectorXd base;
        if (!evaluate(parameters_cf, nlml0, base)) return;
        const double step = std::cbrt(std::numeric_limits<double>::epsilon());
        // Candidates: tied members the data identify.
        std::vector<Index_t> candidates;
        for (Index_t t = 0; t < ties.count(); ++t) {
            const auto index = static_cast<std::size_t>(t);
            if (ties.released[index] || ties.leader[index] == t) continue;
            const auto p = static_cast<std::size_t>(1 + t);
            if (scg_opt_settings.active_parameters.size() ==
                    static_cast<std::size_t>(parameters_cf.size()) &&
                !scg_opt_settings.active_parameters[p])
                continue;
            candidates.push_back(t);
        }
        if (candidates.empty()) return;
        // The quadratic is local to the same prior-width neighborhood used
        // for hyperparameter exploration, intersected with the fit domain.
        const auto lower_step = [&](Index_t p) {
            return std::max(parameter_lower(p) - parameters_cf(p),
                            -parameter_search_halfwidth);
        };
        const auto upper_step = [&](Index_t p) {
            return std::min(parameter_upper(p) - parameters_cf(p),
                            parameter_search_halfwidth);
        };
        const auto gain_at = [&](Index_t t, double curvature) {
            const auto p = 1 + t;
            return detail::quadraticEvidenceGain(base(p), curvature,
                                                 lower_step(p), upper_step(p));
        };
        // Curvature and gain belong to this likelihood at this parameter
        // vector. Changed training rows require their own screening probes.
        // Hutchinson diagonal over the candidate coordinates.
        const std::size_t count = candidates.size();
        std::vector<double> sum(count, 0.0), sum_sq(count, 0.0);
        std::vector<int> settled(count, 0);  // 1 pass, -1 fail, 0 ambiguous
        std::vector<double> curvature(count, 0.0);
        int probes = 0;
        std::mt19937_64 signs(static_cast<std::uint64_t>(
            opt_energy_and_gradient.size() + ties.count()));
        // Under nlml_hessian_vector the product is exact at the factor the
        // base evaluate() built. Without the product, or from the first
        // product that fails, the screen takes the one-sided differences of
        // finite_difference.
        bool hessian_vector_probes = nlmlHessianVectorCurvatureRequested();
        if (hessian_vector_probes &&
            !funcmin::holderHasNlmlHessianVector(objective)) {
            hessian_vector_probes = false;
            noteNlmlHessianVectorFallback(
                "the length-scale tie screen",
                "the objective has no exact NLML Hessian-vector product");
        }
        const auto probe_along = [&](const Eigen::VectorXd& direction,
                                     Eigen::VectorXd& hv) {
            if (hessian_vector_probes) {
                ++probes;
                if (funcmin::holderNlmlHessianVector(
                        objective, opt_R_indices, opt_R_matrix,
                        opt_energy_and_gradient, direction, hv)) {
                    funcmin::mapPenaltyHessianVector(parameters_cf, direction,
                                                     map_objective_config, hv);
                    if (hv.allFinite()) return true;
                }
                --probes;
                hessian_vector_probes = false;
                noteNlmlHessianVectorFallback(
                    "the length-scale tie screen",
                    "the exact NLML Hessian-vector product failed");
            }
            Eigen::VectorXd point = parameters_cf + step * direction;
            double nlml_probe = 0.0;
            Eigen::VectorXd shifted;
            ++probes;
            if (!evaluate(point, nlml_probe, shifted)) return false;
            hv = (shifted - base) / step;
            return true;
        };
        bool stochastic = count > 2;
        if (stochastic) {
            std::vector<int> z(count, 1);
            for (std::size_t i = 1; i <= count; ++i) {
                for (std::size_t c = 0; c < count; ++c)
                    z[c] = (signs() & 1U) ? 1 : -1;
                Eigen::VectorXd direction =
                    Eigen::VectorXd::Zero(parameters_cf.size());
                for (std::size_t c = 0; c < count; ++c)
                    direction(1 + candidates[c]) = z[c];
                Eigen::VectorXd hv;
                if (!probe_along(direction, hv)) {
                    stochastic = false;
                    break;
                }
                for (std::size_t c = 0; c < count; ++c) {
                    const double d = z[c] * hv(1 + candidates[c]);
                    sum[c] += d;
                    sum_sq[c] += d * d;
                }
                if (i < 2) continue;
                std::size_t ambiguous = 0;
                for (std::size_t c = 0; c < count; ++c) {
                    const double mean = sum[c] / static_cast<double>(i);
                    const double variance = std::max(
                        0.0, sum_sq[c] / static_cast<double>(i) - mean * mean);
                    const double error =
                        std::sqrt(variance / static_cast<double>(i - 1));
                    const double low = mean - error, high = mean + error;
                    const auto p = 1 + candidates[c];
                    settled[c] =
                        static_cast<int>(detail::screenQuadraticEvidence(
                            base(p), low, high, occam, lower_step(p),
                            upper_step(p)));
                    curvature[c] = mean;
                    if (settled[c] == 0) ++ambiguous;
                }
                if (ambiguous == 0 || ambiguous <= i) break;
            }
        }
        // Exact probes for the ambiguous candidates, or for all of them
        // when the stochastic screen was not used.
        for (std::size_t c = 0; c < count; ++c) {
            if (stochastic && settled[c] != 0) continue;
            Eigen::VectorXd direction =
                Eigen::VectorXd::Zero(parameters_cf.size());
            direction(1 + candidates[c]) = 1.0;
            Eigen::VectorXd hv;
            if (!probe_along(direction, hv)) {
                settled[c] = -1;
                continue;
            }
            curvature[c] = hv(1 + candidates[c]);
            settled[c] = gain_at(candidates[c], curvature[c]) > occam ? 1 : -1;
        }
        last_tie_screen_probes_ = probes;
        last_tie_screen_hessian_vector_ = hessian_vector_probes;
        last_tie_screen_curvatures_ = curvature;
        std::vector<Index_t> screened;
        std::vector<double> predicted;
        for (std::size_t c = 0; c < count; ++c) {
            if (settled[c] != 1) continue;
            screened.push_back(candidates[c]);
            predicted.push_back(gain_at(candidates[c], curvature[c]));
        }
        int released_now = 0;
        if (!screened.empty()) {
            // Trial release of the screened set.
            const std::vector<bool> released_before = ties.released;
            const Eigen::VectorXd parameters_before = parameters_cf;
            const Eigen::VectorXd prior_weight_before =
                map_objective_config.prior_weight;
            const auto mask_before = scg_opt_settings.active_parameters;
            const Eigen::VectorXd lower_before = parameter_lower;
            const Eigen::VectorXd upper_before = parameter_upper;
            for (const Index_t t: screened)
                ties.released[static_cast<std::size_t>(t)] = true;
            refreshLengthScaleLeaders();
            refresh_tie_structure();
            detail::TiedLengthScaleObjective<std::decay_t<decltype(objective)>>
                tied{objective, *this};
            optimize_objective(tied);
            tieLengthScaleParameters(parameters_cf);
            double nlml_after = 0.0;
            Eigen::VectorXd gradient_after;
            const bool ok = !failedOptimizer &&
                            evaluate(parameters_cf, nlml_after, gradient_after);
            const double change = ok ? nlml0 - nlml_after : 0.0;
            double predicted_total = 0.0;
            for (const double g: predicted)
                predicted_total += g;
            std::vector<Index_t> keep;
            for (std::size_t k = 0; k < screened.size(); ++k) {
                const auto index = static_cast<std::size_t>(screened[k]);
                const double share =
                    predicted_total > 0.0
                        ? change * predicted[k] / predicted_total
                        : change / static_cast<double>(screened.size());
                double& evidence = ties.evidence[index];
                evidence =
                    ok ? std::max(0.0, evidence + share - occam) : evidence;
                if (ok && evidence >= occam) keep.push_back(screened[k]);
            }
            if (report_level >= 1) {
                log_man << "Length-scale ties: trial release of "
                        << screened.size() << " pair type(s)";
                for (std::size_t k = 0; k < screened.size(); ++k)
                    log_man
                        << " " << screened[k] << "/"
                        << ties.parent[static_cast<std::size_t>(screened[k])]
                        << "("
                        << ties.evidence[static_cast<std::size_t>(screened[k])]
                        << ")";
                log_man << (ok ? " changed the objective by " : " failed; ")
                        << (ok ? std::to_string(change) : std::string())
                        << " against " << occam
                        << " per parameter: " << keep.size() << " released.\n";
            }
            if (keep.size() == screened.size() && ok) {
                released_now = static_cast<int>(keep.size());
            } else {
                // Return the others to their groups; a kept release keeps
                // its fitted scale, the next fit refines the rest.
                ties.released = released_before;
                for (const Index_t t: keep)
                    ties.released[static_cast<std::size_t>(t)] = true;
                refreshLengthScaleLeaders();
                if (keep.empty()) {
                    parameters_cf = parameters_before;
                    map_objective_config.prior_weight = prior_weight_before;
                    scg_opt_settings.active_parameters = mask_before;
                    parameter_lower = lower_before;
                    parameter_upper = upper_before;
                    map_objective_config.parameter_lower = parameter_lower;
                    map_objective_config.parameter_upper = parameter_upper;
                } else {
                    refresh_tie_structure();
                    tieLengthScaleParameters(parameters_cf);
                }
                released_now = static_cast<int>(keep.size());
                failedOptimizer = false;
            }
        }
        if (report_level >= 1 && (probes > 0 || released_now > 0)) {
            log_man << "Length-scale ties: " << probes << " probes ("
                    << (stochastic ? "stochastic" : "exact") << "), "
                    << screened.size() << " screened, " << released_now
                    << " released, "
                    << std::count(ties.released.begin(), ties.released.end(),
                                  true)
                    << "/" << ties.count() << " own scales, occam " << occam
                    << ", "
                    << std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0)
                           .count()
                    << " s.\n";
        }
    };
    auto optimize_with_ties = [&](auto& objective) {
        using Objective = std::decay_t<decltype(objective)>;
        if (ties_active) {
            detail::TiedLengthScaleObjective<Objective> tied{objective, *this};
            optimize_objective(tied);
            // The optimizer's iterate is the tied point up to the per-index
            // domain clamps; restate the ties before reading it.
            tieLengthScaleParameters(parameters_cf);
            review_length_scale_ties(objective,
                                     &Objective::evaluateEnergyAndGradient);
        } else {
            optimize_objective(objective);
        }
    };
    if (training_geom_ready) {
#ifdef GPR_LINALG_SCALAPACK
        auto& st = backend().distributed();
        st.initialize();
        if (st.nprocs() > 1) {
            CanonicalDistributedMapObjective objective{*this, training_geom};
            optimize_with_ties(objective);
        } else
#endif
        {
            TrainingGeometryObjective objective{*this, training_geom};
            optimize_with_ties(objective);
        }
    } else {
        optimize_with_ties(*this);
    }

    last_scg_exhausted_iteration_budget_ = false;
    last_fit_iterations_ = 0;
    last_fit_restarts_ = 0;
    last_fit_stop_reason_ = "unset";
    if (last_scg_fallback_used_) {
        const auto& alt = optimizer_state_->scg_alternative;
        last_scg_exhausted_iteration_budget_ = alt.exhaustedIterationBudget;
        last_fit_iterations_ =
            scg_steps_before_fallback + alt.completedIterations;
        last_fit_stop_reason_ =
            alt.exhaustedIterationBudget ? "budget" : "library";
    } else {
        std::visit(
            [&](auto& _popt) {
                using OptType = std::decay_t<decltype(_popt)>;
                if constexpr (std::is_same_v<OptType, funcmin::RgminScg> ||
                              std::is_same_v<OptType, funcmin::RgminOpt>) {
                    last_scg_exhausted_iteration_budget_ =
                        _popt.exhaustedIterationBudget;
                    last_fit_iterations_ = _popt.completedIterations;
                    last_fit_stop_reason_ =
                        _popt.exhaustedIterationBudget ? "budget" : "library";
                }
            },
            optimizer_state_->optimizer);
    }
    if (optimizer_state_->last_fallback_rejected) {
        last_fit_stop_reason_ = "restored scg point";
    }

    project_lengthscales_to_domain(parameters_cf);

    const double skip_scg_threshold =
        objectiveStationaritySkipThreshold(parameters_cf);
    if (!failedOptimizer && !using_loo_objective &&
        !using_local_loo_objective && skip_scg_threshold > 0.0) {
        bool stationarity_cache_ready = false;
        const bool use_bb_stationarity =
            use_hssvd_backend_ && objective_stationarity_bb_valid_;
        // Automatic checks reuse optimizer curvature or evaluate a directional
        // secant when observations change. A dense Hessian costs quadratically
        // many directional probes as environment-specific length scales grow.
        const bool explicit_stationarity_hessian =
            laplace_skip_scg_threshold_ > 0.0 &&
            std::isfinite(laplace_skip_scg_threshold_);
        if (!stationarity_cache_ready && !use_bb_stationarity &&
            explicit_stationarity_hessian) {
            stationarity_cache_ready = cacheObjectiveStationarityHessian(
                opt_R_indices, opt_R_matrix, opt_energy_and_gradient,
                parameters_cf);
        }
        if (!stationarity_cache_ready && !use_bb_stationarity) {
            invalidateObjectiveStationarityHessian();
        }
    } else if (failedOptimizer) {
        invalidateObjectiveStationarityHessian();
    }

    if (this->report_level >= 2) {
        auto elp_time = (std::chrono::steady_clock::now() - start);
        auto elp_seconds =
            std::chrono::duration_cast<std::chrono::duration<double>>(elp_time);

        log_man << "Optimization finished in: " << elp_seconds.count()
                << "s. Success: " << !failedOptimizer << "\n";
        log_man << "Parameter change norm: "
                << (old_parameters_cf - parameters_cf).norm() << "\n";
    }

    captureFittedHyperparameterDensity(
        opt_observation.R, opt_energy_and_gradient, parameters_cf,
        map_objective_config, objective_frame.target_scale, true);
    objective_guard.leave(&parameters_cf);
    return parameters_cf;
}

/**
 * @brief Monitors hyperparameter history for oscillations and adapts the FPS
 * history size.
 *
 * If the ratio of sign flips in the recent history of hyperparameter updates
 * exceeds a threshold, it indicates instability. In response, the size of the
 * data subset for future optimizations is increased.
 *
 * @param new_parameters The latest vector of optimized hyperparameters.
 * @return bool Returns 'true' if the history size was increased (signaling a
 * need to retry), 'false' otherwise.
 */
bool GaussianProcessRegression::monitorAndAdaptHyperparameters(
    const Eigen::VectorXd& new_parameters)
{
    // 1. Store the latest hyperparameter vector and maintain history buffer
    // size.
    hyperparameter_history_.push_back(new_parameters);
    while (static_cast<int>(hyperparameter_history_.size()) >
           monitoring_window_ + 1) {
        hyperparameter_history_.pop_front();
    }

    // 2. Check for instability only if we have enough data and history is not
    // maxed out.
    if (static_cast<int>(hyperparameter_history_.size()) !=
            monitoring_window_ + 1 ||
        fps_options.history >= max_history_) {
        return false;  // Not enough data or already maxed out, so no retry.
    }

    const int num_params = new_parameters.size();
    // A tied member mirrors its leader; only the fitted parameters count.
    const auto counted = [&](int j) {
        const auto& ties = length_scale_ties_;
        if (!ties.valid || j < 1 || j > static_cast<int>(ties.count()))
            return true;
        const auto t = static_cast<std::size_t>(j - 1);
        return ties.leader[t] == static_cast<Index_t>(t);
    };
    int counted_params = 0;
    for (int j = 0; j < num_params; ++j)
        if (counted(j)) ++counted_params;
    const int total_possible_flips = counted_params * (monitoring_window_ - 1);
    if (total_possible_flips <= 0) {
        return false;  // Cannot compute flips, so no retry.
    }

    int sign_flips = 0;
    // Iterate through a 3-point sliding window to check for oscillations.
    for (int i = 0; i < monitoring_window_ - 1; ++i) {
        const Eigen::VectorXd& h_old = hyperparameter_history_[i];
        const Eigen::VectorXd& h_mid = hyperparameter_history_[i + 1];
        const Eigen::VectorXd& h_new = hyperparameter_history_[i + 2];

        Eigen::VectorXd delta1 = h_mid - h_old;
        Eigen::VectorXd delta2 = h_new - h_mid;

        // Check for sign flips for each hyperparameter component
        for (int j = 0; j < num_params; ++j) {
            if (!counted(j)) continue;
            if (delta1(j) * delta2(j) < -1e-9) {  // Using a small tolerance
                sign_flips++;
            }
        }
    }

    // 3. If instability is detected, increase the history size and signal for a
    // retry.
    double flip_ratio = static_cast<double>(sign_flips) / total_possible_flips;
    if (flip_ratio > flip_threshold_) {
        if (report_level >= 1) {
            log_man << "Hyperparameter instability detected! Flip ratio: "
                    << flip_ratio << " > " << flip_threshold_ << "\n";
        }

        int old_history = fps_options.history;
        // A history already at or beyond the cap (the full-set setting is
        // INT_MAX) stays: old_history + increment would overflow.
        if (old_history < max_history_) {
            fps_options.history =
                std::min(old_history + history_increment_, max_history_);
        }

        if (report_level >= 1) {
            log_man << "Increasing FPS history size from " << old_history
                    << " to " << fps_options.history << "\n";
        }

        // Clear history after adjustment to start fresh monitoring on the next
        // attempt.
        hyperparameter_history_.clear();
        return true;  // Signal to retry
    }

    // No instability detected, no retry needed.
    return false;
}

std::size_t GaussianProcessRegression::rgminWarmStartsForTesting()
    const noexcept
{
    if (optimizer_state_ == nullptr) return 0;
    std::size_t warm = optimizer_state_->scg_alternative.warmStarts();
    std::visit(
        [&](const auto& optimizer) {
            using Optimizer = std::decay_t<decltype(optimizer)>;
            if constexpr (std::is_same_v<Optimizer, funcmin::RgminOpt>)
                warm += optimizer.warmStarts();
        },
        optimizer_state_->optimizer);
    return warm;
}

std::size_t GaussianProcessRegression::rgminWarmPairsForTesting() const noexcept
{
    if (optimizer_state_ == nullptr) return 0;
    std::size_t pairs = optimizer_state_->scg_alternative.warmPairs();
    std::visit(
        [&](const auto& optimizer) {
            using Optimizer = std::decay_t<decltype(optimizer)>;
            if constexpr (std::is_same_v<Optimizer, funcmin::RgminOpt>)
                pairs += optimizer.warmPairs();
        },
        optimizer_state_->optimizer);
    return pairs;
}

void GaussianProcessRegression::forgetRgminSessions() noexcept
{
    scg_stalled_ = false;
    scg_stall_scope_ = {};
    if (optimizer_state_ == nullptr) return;
    optimizer_state_->scg_alternative.forgetSession();
    std::visit(
        [&](auto& optimizer) {
            using Optimizer = std::decay_t<decltype(optimizer)>;
            if constexpr (std::is_same_v<Optimizer, funcmin::RgminOpt>)
                optimizer.forgetSession();
        },
        optimizer_state_->optimizer);
}

double GaussianProcessRegression::objectiveStationaritySkipThreshold(
    const Eigen::VectorXd& theta_reference) const noexcept
{
    double threshold = 0.0;
    if (laplace_skip_scg_threshold_ > 0.0 &&
        std::isfinite(laplace_skip_scg_threshold_)) {
        threshold = laplace_skip_scg_threshold_;
    }
    if (objective_stationarity_skip_auto_ && theta_reference.size() > 0 &&
        theta_reference.allFinite()) {
        const double auto_threshold = scg_opt_settings.common.tolerance_sol *
                                      (1.0 + theta_reference.norm());
        if (auto_threshold > 0.0 && std::isfinite(auto_threshold)) {
            threshold = threshold > 0.0 ? std::min(threshold, auto_threshold)
                                        : auto_threshold;
        }
    }
    return threshold;
}

void GaussianProcessRegression::
    evaluateHyperparameterObjectiveEnergyAndGradient(
        const Eigen::VectorXd& w, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
        EnergyAndGradient& energy_and_gradient)
{
    const bool loo =
        hyperparameter_objective_mode_ == HyperparameterObjectiveMode::LOO;
    const bool local_loo = hyperparameter_objective_mode_ ==
                           HyperparameterObjectiveMode::LOCAL_LOO;
    if (loo || local_loo) {
        TrainingKernelGeometry geometry;
        if (canUseTrainingGeometryObjective() &&
            use_training_geometry_handle_ &&
            prepareTrainingKernelGeometry(x, x_ind, geometry)) {
            if (loo) {
                evaluateLeaveOneOutEnergyAndGradientFromGeometry(
                    w, geometry, x, x_ind, y, energy_and_gradient);
            } else {
                evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
                    w, geometry, x, x_ind, y, energy_and_gradient);
            }
            return;
        }
    }
    evaluateEnergyAndGradient(w, x, x_ind, y, energy_and_gradient);
}

double GaussianProcessRegression::computeObjectiveStationarityShiftNorm(
    const EigenMatrix& opt_R_matrix, const Eigen::VectorXd& opt_R_indices,
    const Eigen::VectorXd& opt_y, const Eigen::VectorXd& theta_reference,
    Eigen::VectorXd* shift_out, double* energy_out,
    Eigen::VectorXd* gradient_out)
{
    if (sexpat_cov_func == nullptr || lik_gaussian == nullptr) {
        return std::numeric_limits<double>::infinity();
    }
    if (theta_reference.size() == 0) {
        return std::numeric_limits<double>::infinity();
    }

    // The predicate consumes the Euclidean predicted-shift norm
    //   ||H^{-1} g_new||_2.
    // Laplace stores L with H^{-1} = L L^T. Slice/PSIS and MAP/SCG store U
    // with H = U^T U.
    const Eigen::MatrixXd* L_posterior = nullptr;
    const Eigen::MatrixXd* U_hessian = nullptr;
    const Eigen::MatrixXd* H_inverse = nullptr;
    if (laplace_posterior_ && laplace_posterior_->valid) {
        const Eigen::MatrixXd& L_p = laplace_posterior_->laplace.lScale();
        if (L_p.size() > 0) {
            L_posterior = &L_p;
        }
    }
    if (L_posterior == nullptr && slice_laplace_state_ &&
        slice_laplace_state_->valid &&
        slice_laplace_state_->hessian_chol_U.size() > 0) {
        U_hessian = &slice_laplace_state_->hessian_chol_U;
    }
    if (L_posterior == nullptr && U_hessian == nullptr &&
        objective_stationarity_hessian_valid_ &&
        objective_stationarity_hessian_chol_U_.rows() ==
            theta_reference.size()) {
        U_hessian = &objective_stationarity_hessian_chol_U_;
    }
    if (L_posterior == nullptr && U_hessian == nullptr &&
        objective_stationarity_inverse_hessian_valid_ &&
        objective_stationarity_inverse_hessian_.rows() ==
            theta_reference.size()) {
        H_inverse = &objective_stationarity_inverse_hessian_;
    }
    const bool use_bb_scalar =
        L_posterior == nullptr && U_hessian == nullptr &&
        H_inverse == nullptr && objective_stationarity_bb_valid_ &&
        objective_stationarity_bb_dimension_ == theta_reference.size() &&
        objective_stationarity_bb_inverse_scale_ > 0.0 &&
        std::isfinite(objective_stationarity_bb_inverse_scale_);
    last_stationarity_model_ = L_posterior != nullptr ? 1
                               : U_hessian != nullptr ? 2
                               : H_inverse != nullptr ? 3
                               : use_bb_scalar        ? 4
                                                      : 0;
    if (L_posterior == nullptr && U_hessian == nullptr &&
        H_inverse == nullptr && !use_bb_scalar) {
        return std::numeric_limits<double>::infinity();
    }

    double energy_buf = 0.0;
    Eigen::VectorXd grad_buf = Eigen::VectorXd::Zero(theta_reference.size());
    EnergyAndGradient eg(energy_buf, grad_buf);
    // The marginal likelihood at the reference goes through the fit's
    // cached training geometry, the same route as the optimizer's own
    // evaluations; the live block walk it replaced cost 11_grignard a
    // sixth of its band wall at one evaluation per outer.
    bool device_objective = false;
#ifdef GPR_LINALG_KOKKOS
    device_objective = canUseDevicePosterior();
#endif
    const TrainingKernelGeometry* reference_geometry =
        hyperparameter_objective_mode_ == HyperparameterObjectiveMode::NLML &&
                canUseTrainingGeometryObjective() &&
                use_training_geometry_handle_ && !device_objective
            ? fitGeometryFor(opt_R_matrix, opt_R_indices)
            : nullptr;
    if (reference_geometry != nullptr) {
        evaluateEnergyAndGradientFromGeometry(theta_reference,
                                              *reference_geometry, opt_R_matrix,
                                              opt_R_indices, opt_y, eg);
    } else {
        evaluateHyperparameterObjectiveEnergyAndGradient(
            theta_reference, opt_R_matrix, opt_R_indices, opt_y, eg);
    }
    const Eigen::Index hdim =
        L_posterior != nullptr
            ? L_posterior->rows()
            : (U_hessian != nullptr
                   ? U_hessian->rows()
                   : (H_inverse != nullptr
                          ? H_inverse->rows()
                          : objective_stationarity_bb_dimension_));
    if (!std::isfinite(energy_buf) || grad_buf.size() != hdim ||
        !grad_buf.allFinite()) {
        return std::numeric_limits<double>::infinity();
    }

    if (energy_out != nullptr) *energy_out = energy_buf;
    if (gradient_out != nullptr) *gradient_out = grad_buf;
    Eigen::VectorXd v;
    if (L_posterior != nullptr) {
        v = (*L_posterior) * (L_posterior->transpose() * grad_buf);
    } else if (U_hessian != nullptr) {
        const Eigen::VectorXd rhs = U_hessian->transpose()
                                        .template triangularView<Eigen::Lower>()
                                        .solve(grad_buf);
        v = U_hessian->template triangularView<Eigen::Upper>().solve(rhs);
    } else if (H_inverse != nullptr) {
        v = (*H_inverse) * grad_buf;
    } else {
        if (shift_out != nullptr) {
            *shift_out = objective_stationarity_bb_inverse_scale_ * grad_buf;
        }
        return objective_stationarity_bb_inverse_scale_ * grad_buf.norm();
    }
    if (shift_out != nullptr) *shift_out = v;
    return v.norm();
}

double GaussianProcessRegression::computeLaplaceSkipScgShiftNorm(
    const EigenMatrix& opt_R_matrix, const Eigen::VectorXd& opt_R_indices,
    const Eigen::VectorXd& opt_y)
{
    const Eigen::VectorXd theta_reference =
        sexpat_cov_func ? sexpat_cov_func->combineParameters()
                        : Eigen::VectorXd{};
    return computeObjectiveStationarityShiftNorm(opt_R_matrix, opt_R_indices,
                                                 opt_y, theta_reference);
}

bool GaussianProcessRegression::refreshFullDataPosteriorIfObjectiveStationary(
    const Observation& full_observation, double* shift_norm_out)
{
    if (shift_norm_out != nullptr)
        *shift_norm_out = std::numeric_limits<double>::infinity();
    if (atomic_environment_model_) return false;
    // A retained active correction does not block the test: the full
    // fit the test stands in for rebuilds every row at the held or
    // stepped parameters and replaces the correction either way. Only a
    // pending correction or residual-model fit is a different objective.
    if (hasPendingActivePosteriorRefit() || hasPendingResidualModelRefit())
        return false;
    last_stationarity_model_ = -1;
    if (!objectiveStationaritySkipMayBeActive() || sexpat_cov_func == nullptr) {
        return false;
    }
    if (std::find(scg_opt_settings.active_parameters.begin(),
                  scg_opt_settings.active_parameters.end(),
                  false) != scg_opt_settings.active_parameters.end()) {
        // The full inverse Hessian does not solve the restricted quadratic:
        // its cross terms can move frozen length scales. The selected
        // optimizer owns stationarity and warm steps in the active subspace.
        last_refit_kind_ = 2;
        last_stationarity_shift_ = std::numeric_limits<double>::infinity();
        return false;
    }

    // The stationarity question is asked of the objective the optimizer
    // minimizes: the FPS subset when the training set exceeds the fit
    // history, else the full set. Probing the full-data objective costs
    // an O(N^3) evaluation per probe (45 s each on a 22-atom band at 75
    // configurations) while the fit itself runs on the subset.
    const Observation& fit_observation_ref =
        usesFullObservationForHyperparameterOptimization(full_observation)
            ? full_observation
            : selectOptimizationSubset(full_observation);
    const Observation fit_observation = fit_observation_ref;
    // The fitted theta is already the minimizer of this subset's objective:
    // no probe is needed, and the rows condition at the held theta.
    if (subsetFitUnchanged(fit_observation)) {
        ++unchanged_subset_fit_skips_;
        last_refit_kind_ = 0;
        last_stationarity_shift_ = 0.0;
        if (report_level >= 1) {
            log_man << "The fit subset is unchanged since the last converged "
                       "fit; refreshing the posterior at fixed theta.\n";
        }
        updateModelWithFullData(full_observation);
        return is_decomposed_succesfully;
    }
    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_y;
    aux_func.assembleMatrixOfRepetitiveCoordinates(fit_observation.R,
                                                   opt_R_matrix, opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(fit_observation, opt_y);
    subtractPriorMeanFromTargets(fit_observation.R, fit_observation.E.size(),
                                 opt_y);

    const Eigen::VectorXd raw_theta = sexpat_cov_func->combineParameters();
    Eigen::VectorXd theta_reference = raw_theta;
    OptimizationObjectiveFrameGuard objective_guard(*this);
    objective_guard.enter(opt_y, fit_observation.E.size(), &theta_reference);
    const double skip_threshold =
        objectiveStationaritySkipThreshold(theta_reference);
    if (!(skip_threshold > 0.0) || !std::isfinite(skip_threshold)) {
        objective_guard.leave(&theta_reference);
        setParameters(raw_theta);
        return false;
    }
    Eigen::VectorXd shift;
    double energy_reference = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd gradient_reference;
    double shift_norm = computeObjectiveStationarityShiftNorm(
        opt_R_matrix, opt_R_indices, opt_y, theta_reference, &shift,
        &energy_reference, &gradient_reference);
    // Under nlml_hessian_vector the scale along the gradient is the exact
    // Barzilai-Borwein step |g|^2 / g^T H g, with H g the NLML product at a
    // factor rebuilt at the reference point. Without the product, or when it
    // fails, the secant below supplies the scale as under finite_difference.
    if (!std::isfinite(shift_norm) && nlmlHessianVectorCurvatureRequested() &&
        !exactNlmlHessianVectorAvailable()) {
        noteNlmlHessianVectorFallback(
            "the stationarity check",
            "the objective has no exact NLML Hessian-vector product");
    } else if (!std::isfinite(shift_norm) &&
               nlmlHessianVectorCurvatureRequested()) {
        double energy_here = std::numeric_limits<double>::quiet_NaN();
        Eigen::VectorXd gradient_here =
            Eigen::VectorXd::Zero(theta_reference.size());
        EnergyAndGradient eg_here(energy_here, gradient_here);
        evaluateEnergyAndGradient(theta_reference, opt_R_matrix, opt_R_indices,
                                  opt_y, eg_here);
        Eigen::VectorXd hessian_vector;
        if (std::isfinite(energy_here) && gradient_here.allFinite() &&
            gradient_here.norm() > 0.0 &&
            evaluateNlmlHessianVector(opt_R_indices, opt_R_matrix, opt_y,
                                      gradient_here, hessian_vector) &&
            hessian_vector.size() == gradient_here.size() &&
            hessian_vector.allFinite()) {
            energy_reference = energy_here;
            gradient_reference = gradient_here;
            const double denom = gradient_here.dot(hessian_vector);
            if (denom > 0.0 && std::isfinite(denom)) {
                const double alpha = gradient_here.squaredNorm() / denom;
                if (alpha > 0.0 && std::isfinite(alpha)) {
                    shift = alpha * gradient_here;
                    shift_norm = shift.norm();
                    last_stationarity_model_ = 6;
                }
            }
        }
        if (!std::isfinite(shift_norm)) {
            noteNlmlHessianVectorFallback(
                "the stationarity check",
                "the exact NLML Hessian-vector product failed or had no "
                "positive curvature along the gradient");
        }
    }
    // No cached curvature model of the objective being fitted. Under the
    // leave-one-out objectives the refit runs: a one-probe secant along the
    // gradient measures curvature along that direction only and, from a
    // collapsed seed where the LOO gradient is flat, reported a
    // microscopic shift and held the seed for a whole run (Baker 01_hcn
    // under LOO, oracle count tripled). Under the marginal likelihood the
    // secant is the Barzilai-Borwein scale of the objective whose optimum
    // the previous fit certified, and it is what kept every refit at a
    // fraction of a second on the boards: without it every refit ran the
    // exact-Hessian probes (24-34 s each on 17_claisen and 16_h2po4_anion,
    // with the dense kernel rebuild that took both cells to the OOM killer).
    if (!std::isfinite(shift_norm) &&
        hyperparameter_objective_mode_ == HyperparameterObjectiveMode::NLML) {
        // The probes evaluate the same NLML the fit minimizes; through the
        // training geometry they apply theta to the cached per-block
        // geometry instead of rebuilding every pair derivative live (a
        // 22-atom band spent a seventh of its wall in these two probes).
        TrainingKernelGeometry probe_geometry;
        const bool probe_geometry_ready =
            canUseTrainingGeometryObjective() &&
            use_training_geometry_handle_ &&
            prepareTrainingKernelGeometry(opt_R_matrix, opt_R_indices,
                                          probe_geometry, /*reused=*/true);
        const auto probe = [&](const Eigen::VectorXd& theta,
                               EnergyAndGradient& eg) {
            if (probe_geometry_ready)
                evaluateEnergyAndGradientFromGeometry(theta, probe_geometry,
                                                      opt_R_matrix,
                                                      opt_R_indices, opt_y, eg);
            else
                evaluateEnergyAndGradient(theta, opt_R_matrix, opt_R_indices,
                                          opt_y, eg);
        };
        if (gradient_reference.size() == 0) {
            double energy_here = std::numeric_limits<double>::quiet_NaN();
            gradient_reference = Eigen::VectorXd::Zero(theta_reference.size());
            EnergyAndGradient eg_here(energy_here, gradient_reference);
            probe(theta_reference, eg_here);
            energy_reference = energy_here;
        }
        const double g_norm = gradient_reference.allFinite()
                                  ? gradient_reference.norm()
                                  : std::numeric_limits<double>::quiet_NaN();
        if (std::isfinite(g_norm) && g_norm > 0.0 &&
            std::isfinite(energy_reference)) {
            const double tau =
                std::sqrt(std::numeric_limits<double>::epsilon()) *
                (1.0 + theta_reference.norm());
            const Eigen::VectorXd s_probe =
                -(tau / g_norm) * gradient_reference;
            const Eigen::VectorXd theta_probe = theta_reference + s_probe;
            double energy_probe = std::numeric_limits<double>::quiet_NaN();
            Eigen::VectorXd gradient_probe =
                Eigen::VectorXd::Zero(theta_reference.size());
            EnergyAndGradient eg_probe(energy_probe, gradient_probe);
            probe(theta_probe, eg_probe);
            if (gradient_probe.allFinite()) {
                const Eigen::VectorXd y_probe =
                    gradient_probe - gradient_reference;
                const double denom = s_probe.dot(y_probe);
                if (denom > 0.0 && std::isfinite(denom)) {
                    const double alpha = s_probe.squaredNorm() / denom;
                    if (alpha > 0.0 && std::isfinite(alpha)) {
                        shift = alpha * gradient_reference;
                        shift_norm = shift.norm();
                        last_stationarity_model_ = 5;
                    }
                }
            }
        }
    }
    // Still no curvature model (leave-one-out objectives, or a secant that
    // did not validate): the refit runs.
    if (!std::isfinite(shift_norm)) {
        if (shift_norm_out != nullptr) *shift_norm_out = shift_norm;
        last_stationarity_shift_ = shift_norm;
        last_stationarity_threshold_ = skip_threshold;
        objective_guard.leave(&theta_reference);
        setParameters(raw_theta);
        if (report_level >= 1) {
            log_man << "Objective refit: no cached curvature model for the "
                       "fitted objective.\n";
        }
        last_refit_kind_ = 2;
        return false;
    }
    if (shift_norm_out != nullptr) *shift_norm_out = shift_norm;
    last_stationarity_shift_ = shift_norm;
    last_stationarity_threshold_ = skip_threshold;
    // A Newton step within sqrt(eps) of the skip threshold is the
    // curvature probe's own rounding. Hold theta instead of launching
    // a refit that would move the length scales by a last bit.
    if (!std::isfinite(shift_norm) ||
        gpr::numerics::exceedsThreshold(shift_norm, skip_threshold)) {
        // The optimum moved. The predicted shift is the Newton step of
        // the cached objective model at the new data: take it on descent
        // as the optimizer's warm start. One accepted step is not a fit:
        // held as the refit it leaves the lengthscales where the previous
        // data put them and the band relaxes on a stale model (Baker
        // 12_ethane: magnitude decayed from 0.67 to 0.27 over 120 outers
        // and the cell timed out). The optimizer's own tolerance decides
        // when the objective is stationary.
        bool newton_accepted = false;
        if (std::isfinite(shift_norm) && std::isfinite(energy_reference) &&
            shift.size() == theta_reference.size() && shift.allFinite()) {
            const Eigen::VectorXd theta_trial = theta_reference - shift;
            double energy_trial = std::numeric_limits<double>::quiet_NaN();
            Eigen::VectorXd grad_trial =
                Eigen::VectorXd::Zero(theta_trial.size());
            EnergyAndGradient eg_trial(energy_trial, grad_trial);
            // The trial is judged on the objective the reference was
            // measured on; the parameters it maps to must be finite and
            // positive (a secant step scaled by a wild curvature estimate
            // can send log-parameters past the exponent range, which
            // setParameters rejects: 01_hcn aborted there).
            bool trial_ok = theta_trial.allFinite();
            if (trial_ok) {
                evaluateHyperparameterObjectiveEnergyAndGradient(
                    theta_trial, opt_R_matrix, opt_R_indices, opt_y, eg_trial);
            }
            if (trial_ok && std::isfinite(energy_trial) &&
                grad_trial.allFinite() && energy_trial < energy_reference) {
                Eigen::VectorXd theta_accepted = theta_trial;
                objective_guard.leave(&theta_accepted);
                bool applied = theta_accepted.allFinite();
                if (applied) {
                    try {
                        setParameters(theta_accepted);
                    } catch (const std::invalid_argument&) {
                        applied = false;
                    }
                }
                if (!applied) {
                    // Re-enter the frame so the refit branch below can
                    // leave it and restore the raw parameters.
                    objective_guard.enter(opt_y, fit_observation.E.size(),
                                          &theta_reference);
                }
                newton_accepted = applied;
                if (report_level >= 1) {
                    log_man
                        << "Objective warm start: ||H^-1 g_new||=" << shift_norm
                        << " >= " << skip_threshold << ", objective "
                        << energy_reference << " -> " << energy_trial << ".\n";
                }
            }
        }
        if (!newton_accepted) {
            objective_guard.leave(&theta_reference);
            setParameters(raw_theta);
            if (report_level >= 1) {
                log_man << "Objective refit: ||H^-1 g_new||=" << shift_norm
                        << " >= " << skip_threshold << ".\n";
            }
            last_refit_kind_ = 2;
            return false;
        }
        // The caller runs the optimizer from the warm-started parameters.
        last_refit_kind_ = 1;
        return false;
    }
    objective_guard.leave(&theta_reference);
    setParameters(raw_theta);
    if (report_level >= 1) {
        log_man << "Objective fixed-theta refresh: ||H^-1 g_new||="
                << shift_norm << " < " << skip_threshold << ".\n";
    }
    last_refit_kind_ = 0;
    updateModelWithFullData(full_observation);
    return is_decomposed_succesfully;
}

void GaussianProcessRegression::setSliceLaplaceHessianCholForTesting(
    const Eigen::MatrixXd& U)
{
    laplace_posterior_.reset();
    slice_laplace_state_ = std::make_unique<SliceLaplaceState>();
    slice_laplace_state_->hessian_chol_U = U;
    slice_laplace_state_->valid = U.rows() > 0 && U.rows() == U.cols();
}

bool GaussianProcessRegression::cacheObjectiveStationarityHessian(
    const Eigen::VectorXd& opt_R_indices, const EigenMatrix& opt_R_matrix,
    const Eigen::VectorXd& opt_y, const Eigen::VectorXd& theta_reference)
{
    invalidateObjectiveStationarityHessian();
    if (theta_reference.size() == 0) return false;

    double energy_buf = 0.0;
    Eigen::VectorXd grad_buf = Eigen::VectorXd::Zero(theta_reference.size());
    EnergyAndGradient eg(energy_buf, grad_buf);
    evaluateHyperparameterObjectiveEnergyAndGradient(
        theta_reference, opt_R_matrix, opt_R_indices, opt_y, eg);
    if (!std::isfinite(energy_buf) || !grad_buf.allFinite()) return false;

    Eigen::MatrixXd H;
    if (!assembleExactHessian(opt_R_indices, opt_R_matrix, opt_y,
                              static_cast<int>(theta_reference.size()), H)) {
        return false;
    }
    if (H.rows() != theta_reference.size() ||
        H.cols() != theta_reference.size() || !H.allFinite()) {
        return false;
    }

    H = 0.5 * (H + H.transpose().eval());
    const double scale = std::max(1.0, H.cwiseAbs().maxCoeff());
    Eigen::LLT<Eigen::MatrixXd> llt(H);
    if (llt.info() != Eigen::Success) {
        const double eps = std::numeric_limits<double>::epsilon();
        bool factored = false;
        for (int attempt = 0; attempt < 12; ++attempt) {
            Eigen::MatrixXd H_jittered = H;
            const double jitter =
                scale * std::sqrt(eps) * std::pow(10.0, attempt);
            H_jittered.diagonal().array() += jitter;
            llt.compute(H_jittered);
            if (llt.info() == Eigen::Success) {
                factored = true;
                break;
            }
        }
        if (!factored) return false;
    }

    objective_stationarity_hessian_chol_U_ = llt.matrixU();
    objective_stationarity_hessian_valid_ =
        objective_stationarity_hessian_chol_U_.rows() == theta_reference.size();
    return objective_stationarity_hessian_valid_;
}

bool GaussianProcessRegression::cacheObjectiveStationarityInverseHessian(
    const Eigen::MatrixXd& H_inverse, const Eigen::VectorXd& theta_reference)
{
    invalidateObjectiveStationarityHessian();
    if (theta_reference.size() == 0) return false;
    if (H_inverse.rows() != theta_reference.size() ||
        H_inverse.cols() != theta_reference.size() || !H_inverse.allFinite()) {
        return false;
    }

    Eigen::MatrixXd H_inverse_sym =
        0.5 * (H_inverse + H_inverse.transpose().eval());
    Eigen::LLT<Eigen::MatrixXd> llt(H_inverse_sym);
    if (llt.info() != Eigen::Success) return false;

    objective_stationarity_inverse_hessian_ = std::move(H_inverse_sym);
    objective_stationarity_inverse_hessian_valid_ =
        objective_stationarity_inverse_hessian_.rows() ==
        theta_reference.size();
    return objective_stationarity_inverse_hessian_valid_;
}

void GaussianProcessRegression::publishDroppedObjectivePosterior(
    const Observation& observation)
{
    if (!objective_factor_needs_refit_) return;
    updateModelWithFullData(observation);
}

void GaussianProcessRegression::updateModelWithFullData(
    const Observation& full_observation)
{
    ScopedPhaseTimer condition_timer(PhaseTimers::condition_seconds);
    detail::requireJointTrainingObservation(
        full_observation, "GaussianProcessRegression::updateModelWithFullData");
    if (atomic_environment_model_) {
        clearModeRefitHint();
        fitAtomicEnvironmentModel(full_observation, false);
        return;
    }
    // A metric correction lives on the rows after the background fit.
    // Rebuilding the pair factor on the whole set would make those rows part of
    // the background and leave the next correction with only the last row. The
    // band drops the pair factor between outers; rebuild that factor on the
    // background alone, then put the correction back on the suffix.
    if (active_posterior_ && metric_kernel_chart_ != MetricKernelChart::Off) {
        if (refreshActivePosterior(full_observation)) return;
        const Eigen::Index background_rows = full_fit_observations_.R.rows();
        const bool suffix =
            !is_decomposed_succesfully && background_rows > 0 &&
            full_observation.R.rows() > background_rows &&
            full_observation.R.cols() == full_fit_observations_.R.cols() &&
            (full_observation.R.topRows(background_rows).array() ==
             full_fit_observations_.R.array())
                .all();
        if (suffix) {
            const auto kept = active_posterior_;
            const Observation background = full_fit_observations_;
            active_posterior_.reset();
            updateModelWithFullData(background);
            active_posterior_ = kept;
            if (is_decomposed_succesfully &&
                refreshActivePosterior(full_observation))
                return;
            active_posterior_.reset();
        }
    }
    objective_factor_needs_refit_ = false;
    // Automatic selection and its candidate model build run before this
    // rebuild mutates the posterior. A refusal throws and leaves the previous
    // model in place; a deferral (fewer than two geometries) keeps the exact
    // path. Fixed counts do not enter this branch.
    int selected_features = rff_features_requested_;
    std::optional<RFFModel> staged_auto_rff;
    if (rff_auto_) {
        const RFFFeatureSelection selection =
            selectRFFFeatures(full_observation);
        selected_features = selection.accepted ? selection.features : 0;
        if (selected_features > 0 && full_observation.E.size() > 0) {
            const Eigen::Index n_design =
                full_observation.R.rows() * (1 + full_observation.R.cols());
            if (n_design < 2 * static_cast<Eigen::Index>(selected_features)) {
                RFFFeatureSelection failed = rff_selection_;
                failed.accepted = false;
                failed.features = 0;
                failed.status = "rejected";
                failed.detail =
                    "RFF feature selection refused: the validated count is not "
                    "twice overdetermined on the full design. No feature count "
                    "was installed.";
                rff_selection_ = failed;
                logRFFFeatureSelection(failed);
                throw RFFFeatureSelectionError(std::move(failed));
            }
            try {
                double energy_noise = 0.0;
                double gradient_noise = 0.0;
                const Observation residual = rffStandardizedResidual(
                    full_observation, energy_noise, gradient_noise);
                std::shared_ptr<const linalg::MpiCommunicator> comm;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
                const auto comm_ctx = mpiContext();
                if (comm_ctx.comm != linalg::kMpiCommNull) {
                    comm = std::make_shared<linalg::MpiCommunicator>(
                        comm_ctx.comm);
                }
#endif
                RFFModel candidate = comm ? RFFModel(comm) : RFFModel();
                candidate.build(*sexpat_cov_func, atoms_config, residual,
                                selected_features, energy_noise,
                                gradient_noise);
                PhaseTimers::notePeak("rff_build");
                staged_auto_rff = std::move(candidate);
            } catch (const RFFFeatureSelectionError&) {
                throw;
            } catch (const std::exception& ex) {
                RFFFeatureSelection failed = rff_selection_;
                failed.accepted = false;
                failed.features = 0;
                failed.status = "rejected";
                failed.detail = std::string(
                                    "RFF feature selection refused after "
                                    "validation: the chosen model did not "
                                    "build (") +
                                ex.what() +
                                "). No feature count was installed.";
                rff_selection_ = failed;
                logRFFFeatureSelection(failed);
                throw RFFFeatureSelectionError(std::move(failed));
            }
        }
    }
    active_posterior_.reset();
    // The rebuild below replaces the predictive factor. A prediction that
    // lands in the middle of that rebuild must not discard it. Selection
    // above can refuse and leave the previous factor in place, so the
    // signature stays predictive until this mutation starts.
    PredictiveReconcileGuard reconcile_guard(*this);
    serial_factor_signature_.predictive = false;
    solved_weights_signature_.predictive = false;
    full_fit_observations_ = full_observation;
#ifdef GPR_LINALG_SCALAPACK
    scalapack_state_->parked_training_cholesky.clear();
#endif
    ++full_data_rebuilds_for_testing_;
    ++factor_epoch_;
    aux::AuxiliaryFunctionality aux_func;

    if (this->report_level >= 2) {
        log_man << "Full-data rebuild: assemble observations n="
                << full_observation.R.rows()
                << " dim=" << full_observation.R.cols() << ".\n";
    }

    // Assemble matrices with the full dataset.
    aux_func.assembleMatrixOfRepetitiveCoordinates(full_observation.R, R_matrix,
                                                   R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(full_observation,
                                                 energy_and_gradient);
    subtractPriorMeanFromTargets(full_observation.R, full_observation.E.size(),
                                 energy_and_gradient);
    if (this->report_level >= 2) {
        log_man << "Full-data rebuild: assembled design rows="
                << R_matrix.rows() << " cols=" << R_matrix.cols()
                << " targets=" << energy_and_gradient.size() << ".\n";
    }
    standardizeTargets(energy_and_gradient, full_observation.E.size());
    if (this->report_level >= 2) {
        log_man << "Full-data rebuild: targets standardized scale=" << y_scale_
                << " mean=" << y_mean_ << ".\n";
    }
    ++laplace_model_revision_;
    // Do not reset laplace_posterior_ here. The stamp on the cached posterior
    // captures the old laplace_model_revision_; ensureLaplacePosterior()
    // detects the mismatch and rebuilds on next use. Keeping the old H around
    // is required for the Laplace-driven skip-SCG predicate, which uses the
    // old H to estimate the Newton-step magnitude under the new data.

    // RFF scale cutoff. Above n_design >= 2*D_rff the exact dual-kernel
    // eigensolve (O(rank^3) per outer; the rank-6000 hermes_123
    // bottleneck) is replaced by the RFF Bayesian linear
    // regression (O(N D D_rff + D_rff^3), self-contained on the
    // standardized residual via its own BLR precision). The RFF model then
    // supplies BOTH the predict mean and variance, so the eigensolve is skipped
    // entirely. Below the cutoff (small-rank systems) this branch is
    // never taken and the exact path below runs bit-identically -- the
    // artifact-free guarantee. The 2x-overdetermined guard keeps the BLR
    // posterior well-conditioned (matches the layered-RFF gate). RFF
    // build failure falls through to the exact decompose.
    rff_replaces_exact_ = false;
    // A count of 0 disables the feature model. The exact posterior below
    // is what a model that never requested features publishes; an earlier
    // feature fit is not that posterior. Automatic deferral already took
    // this arm. A refusal throws above and does not reach it.
    if (selected_features == 0) {
        rff_features_ = 0;
        rff_standardized_targets_ = false;
        rff_model_.clear();
    }
    if (selected_features > 0 && full_observation.E.size() > 0) {
        const Eigen::Index n_design =
            full_observation.R.rows() * (1 + full_observation.R.cols());
        if (n_design >= 2 * static_cast<Eigen::Index>(selected_features)) {
            try {
                if (rff_auto_) {
                    rff_model_ = std::move(*staged_auto_rff);
                    rff_features_ = selected_features;
                    rff_standardized_targets_ = true;
                } else {
                    buildRFFModel(full_observation, selected_features);
                }
                C.resize(0, 0);
                clearTrainingCholeskyFactor();
                a.resize(0);
                b.resize(0);
                descriptor_predictor_ready_ = false;
                clearHssvdBasisState();
                rff_replaces_exact_ = true;
                is_decomposed_succesfully = true;
                notePredictiveFactorSignature();
                if (this->report_level >= 2) {
                    log_man << "Full-data rebuild: RFF replaces exact solve "
                               "(n_design="
                            << n_design
                            << " >= 2*D_rff=" << 2 * selected_features
                            << ", D_rff=" << selected_features
                            << "); dual-kernel eigensolve skipped.\n";
                }
                return;
            } catch (const RFFFeatureSelectionError&) {
                throw;
            } catch (const std::exception& ex) {
                rff_replaces_exact_ = false;
                rff_features_ = 0;
                rff_standardized_targets_ = false;
                if (this->report_level >= 1) {
                    log_man << "RFF replace build failed: " << ex.what()
                            << "; falling back to exact decompose.\n";
                }
            }
        }
    }

    // Re-decompose the covariance matrix with new hyperparameters and full data
    if (this->report_level >= 2) {
        log_man << "Full-data rebuild: covariance decompose start hssvd="
                << (use_hssvd_backend_ ? 1 : 0) << ".\n";
    }
    bool posterior_refreshed = false;
    const auto condition_on_rows = [&]() {
        posterior_refreshed = false;
        if (use_hssvd_backend_) {
            posterior_refreshed = refreshFullDataPosteriorHssvd();
            is_decomposed_succesfully = posterior_refreshed;
        }
        if (!posterior_refreshed) {
            is_decomposed_succesfully =
                decomposeCovarianceMatrix(R_matrix, R_indices);
        }
    };
    condition_on_rows();
    // Robust rows: one EM sweep per rebuild. The E-step reads the
    // conditioned model's leave-one-geometry-out residuals; the M-step
    // is the same conditioning with the reweighted noise.
    if (is_decomposed_succesfully && robust_nu_ > 0.0 &&
        updateRobustRowWeights(full_observation)) {
        condition_on_rows();
    }
    if (this->report_level >= 2) {
        log_man << "Full-data rebuild: covariance decompose status="
                << (is_decomposed_succesfully ? 1 : 0)
                << " hssvd_valid=" << (hssvd_basis_valid_ ? 1 : 0)
                << " hssvd_rank=" << hssvd_basis_.rank() << ".\n";
    }

    if (!is_decomposed_succesfully) {
        if (report_level >= 1) {
            log_man << "Warning! Matrix L is not positive definite after "
                       "re-evaluation with full dataset.\n";
        }
    } else if (!posterior_refreshed) {
        if (this->report_level >= 2) {
            log_man << "Full-data rebuild: posterior refresh start.\n";
        }
        refreshPosteriorWeights(energy_and_gradient);
        if (this->report_level >= 2) {
            log_man << "Full-data rebuild: posterior refresh done.\n";
        }
    }
    if (is_decomposed_succesfully) notePredictiveFactorSignature();

    if (this->report_level >= 2) {
        log_man << "Final model updated with " << full_observation.R.rows()
                << " data points.\n";
        log_man << "magnSigma2: " << sexpat_cov_func->getMagnSigma2() << "\n";
        log_man << "lengthScales:\n"
                << Eigen::Map<Eigen::VectorXd>(
                       sexpat_cov_func->getLengthScaleRef().data(),
                       sexpat_cov_func->getLengthScaleRef().size())
                << "\n";
    }
    if (report_level >= 2 && backend().mpi().rank == 0) {
        const auto& ls = sexpat_cov_func->getLengthScaleRef();
        std::fprintf(stderr, "[GPR_TRACE_LS] N=%lld magnSigma2=%.6g ls=[",
                     static_cast<long long>(full_observation.R.rows()),
                     sexpat_cov_func->getMagnSigma2());
        for (Eigen::Index k = 0; k < ls.size(); ++k)
            std::fprintf(stderr, "%s%.6g", k ? " " : "", *(ls.data() + k));
        std::fprintf(stderr, "] sigma2n=%.6g\n",
                     lik_gaussian ? lik_gaussian->getSigma2() : -1.0);
    }
}

void GaussianProcessRegression::updateConfiguration(
    const AtomsConfiguration& conf_info)
{
    const bool changed_pair_hierarchy =
        atoms_config.n_pt != conf_info.n_pt ||
        atoms_config.n_base_pt != conf_info.n_base_pt ||
        atoms_config.pair_type_parent != conf_info.pair_type_parent;
    const AtomsConfiguration& kernel_conf = sexpat_cov_func != nullptr
                                                ? sexpat_cov_func->getConfInfo()
                                                : atoms_config;
    const double far_radius =
        sexpat_cov_func != nullptr ? sexpat_cov_func->farFieldRadius() : 0.0;
    if (!detail::sameSexpatGeometry(kernel_conf, conf_info, far_radius,
                                    far_radius) ||
        (atomic_environment_model_ &&
         !sameAtomicEnvironmentGeometry(atoms_config, conf_info))) {
        // Pair features determine every posterior representation, including
        // parked factors whose dimensions can match a different environment.
        invalidateLikelihoodNoiseDependentState();
        pending_hyperparameter_posterior_ = {};
        serial_factor_signature_.valid = false;
        serial_factor_signature_.predictive = false;
        active_posterior_.reset();
        full_fit_observations_.clear();
        active_kernel_evidence_.clear();
        clearModeRefitHint();
        ++factor_epoch_;
    }
    this->atoms_config = conf_info;
    // Geometry updates retain learned releases. A changed chemical typing
    // requires the hierarchy that belongs to those pair indices.
    if (changed_pair_hierarchy) configureLengthScaleTies(conf_info);
    configureZBLPriorMean(conf_info);
    configureFFPriorMean(conf_info);

    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->setConfInfo(conf_info);
    }

    is_training_cov_matrix_evaluated = false;
    ++laplace_model_revision_;
    laplace_posterior_.reset();
    invalidateObjectiveStationarityHessian();
}

void GaussianProcessRegression::optimizeFactorized(
    const Observation& observation)
{
    // For ARD (multiple lengthscales per pairtype), the factorized path
    // does not apply. Fall back to the SCG-based optimizer.
    if (sexpat_cov_func->getLengthScaleRef().cols() > 1) {
        optimize(observation);
        return;
    }

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;

    // Assemble training coordinates and targets
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, opt_R_matrix,
                                                   opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(observation,
                                                 opt_energy_and_gradient);
    subtractPriorMeanFromTargets(observation.R, observation.E.size(),
                                 opt_energy_and_gradient);
    standardizeTargets(opt_energy_and_gradient, observation.E.size());

    // Kt is the unit signal kernel. The grid variable is rho, and the
    // observation noise installed below is sf2 * rho.
    const ProfiledKernelScale scale = profileUnitKernelScale(
        *this, opt_R_matrix, opt_R_indices, opt_energy_and_gradient);
    if (!scale.ok) {
        failedOptimizer = true;
        return;
    }
    failedOptimizer = false;

    sexpat_cov_func->setMagnSigma2(scale.signal);
    const double fitted_physical = trainingToPhysicalNoiseVariance(scale.noise);
    if (synchronizeEffectiveLikelihoodNoise(fitted_physical, nullptr) ==
        LikelihoodNoiseVarianceUpdate::Invalid) {
        lik_gaussian->setSigma2(scale.noise);
        sigma2 = fitted_physical;
        last_effective_training_sigma2_ = scale.noise;
    }

    if (this->report_level >= 2) {
        log_man << "Factorized optimization: noise=" << scale.noise
                << " prefactor=" << scale.signal << " NLML=" << scale.nlml
                << "\n";
    }

    // Rebuild the model with optimal parameters using the full dataset
    updateModelWithFullData(observation);
}

bool GaussianProcessRegression::observationBandInfluence(
    const Observation& observation, const Coord& band_positions,
    Eigen::VectorXd& influence, bool collective)
{
    return observationBandInfluence(observation, band_positions, influence,
                                    collective, {});
}

bool GaussianProcessRegression::observationBandInfluence(
    const Observation& observation, const Coord& band_positions,
    Eigen::VectorXd& influence, bool collective,
    const std::vector<char>& protected_rows, Eigen::VectorXd* removal_norm)
{
    // Exact block downdate (scripts/derive_adaptive_pruning_influence.py):
    // removing observation j shifts the posterior mean at query x* by
    //   k(x*,X) P E_j (E_j^T P E_j)^{-1} E_j^T alpha,   P = C^{-1},
    // whose first factor is the block leave-one-out residual and whose
    // second is the smoother's reliance on j at x*.
    //
    // The mean is not the whole story. Removing a row also widens the
    // posterior at x*, by the quadratic form
    //   w_j^T (E_j^T P E_j)^{-1} w_j,   w_j = (k(x*,X) P) E_j,
    // which is non-negative because the middle factor is a diagonal
    // block of a positive definite inverse: dropping data never
    // sharpens a belief. Acquisition reads that variance, so a row can
    // leave the predicted energy untouched and still move where the
    // search looks next. Scoring the mean alone lets such a row be
    // dropped as inert and then changes the acquisition sequence, which
    // is the opposite of inert.
    //
    // Reported per observation as the worst over the band's energy
    // channel and every Cartesian force channel of the mean shift and
    // the standard-deviation inflation, both in the model's own target
    // units so one noise-sigma gate covers both. A row that leaves the
    // energy profile untouched can still move a force the search reads.
    const Eigen::Index n_obs = observation.R.rows();
    const Eigen::Index dim = observation.R.cols();
    if (n_obs == 0 || dim == 0 || band_positions.rows() == 0 ||
        band_positions.cols() != dim || observation.E.size() != n_obs ||
        observation.G.rows() != n_obs || observation.G.cols() != dim ||
        (!protected_rows.empty() &&
         protected_rows.size() != static_cast<std::size_t>(n_obs))) {
        return false;
    }
    const Eigen::Index block = dim + 1;
    Eigen::VectorXi excluded = Eigen::VectorXi::Zero(n_obs);
    for (std::size_t row = 0; row < protected_rows.size(); ++row)
        excluded(static_cast<Eigen::Index>(row)) = protected_rows[row] != 0;

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, x, x_ind);
    Eigen::VectorXd y;
    aux_func.assembleVectorFromEnergyAndGradient(observation, y);
    subtractPriorMeanFromTargets(observation.R, observation.E.size(), y);
    // updateModelWithFullData standardizes these targets before the
    // factorization, and the likelihood noise is stored in the same units.
    // The mean shift and the variance inflation are scored against that
    // noise, so they have to be computed from the standardized targets.
    standardizeTargets(y, observation.E.size());

    const Eigen::Index order = y.size();
    // A count-dependent nugget prevents appending to a factor, but a factor
    // at this exact order already contains the required regularization.
    bool reuse_factor = !use_hssvd_backend_ && !active_posterior_ &&
                        !use_correction_ && sexpat_cov_func != nullptr &&
                        lik_gaussian != nullptr &&
                        !sexpat_cov_func->usesManifoldChart() &&
                        !sexpat_cov_func->usesGeodesicHeatKernel() &&
                        hasTrainingCholeskyFactor(order);
    if (reuse_factor) {
        const EigenMatrix ordered_rows = permuteTrainingRows(x);
#ifdef GPR_LINALG_KOKKOS
        if (hasDevicePosterior()) {
            const auto& lengths = sexpat_cov_func->getLengthScaleRef();
            reuse_factor = device_posterior_->matchesTraining(
                ordered_rows, permuteTrainingVector(x_ind),
                lik_gaussian->evaluateTrainingVariance(ordered_rows),
                Eigen::Map<const Eigen::VectorXd>(lengths.data(),
                                                  lengths.size()),
                sexpat_cov_func->getMagnSigma2(),
                const_cov_fun->getConstSigma2(), kernelNuggetCoefficient(order),
                jitter_sigma2);
        } else {
#endif
#ifdef GPR_LINALG_SCALAPACK
            const auto& signature =
                scalapack_state_->distributed_factor_signature;
            reuse_factor =
                (collective || !backend().mpi().is_distributed()) &&
                signature.jitter == 0.0 &&
                signature.configured_jitter == jitter_sigma2 &&
                detail::sameSexpatGeometry(signature.kernel_configuration,
                                           sexpat_cov_func->getConfInfo(),
                                           signature.far_field_radius,
                                           sexpat_cov_func->farFieldRadius());
#else
        const auto& signature = serial_factor_signature_;
        reuse_factor =
            signature.valid && signature.indices.size() == x_ind.size() &&
            signature.jitter_sigma2 == jitter_sigma2 &&
            !signature.manifold_chart && !signature.geodesic_heat &&
            signature.indices == permuteTrainingVector(x_ind) &&
            detail::sameSexpatGeometry(
                signature.kernel_geometry, sexpat_cov_func->getConfInfo(),
                signature.far_field_radius, sexpat_cov_func->farFieldRadius());
#endif
            reuse_factor =
                reuse_factor && signature.valid &&
                signature.nugget_coefficient ==
                    kernelNuggetCoefficient(order) &&
                signature.theta == sexpat_cov_func->combineParameters() &&
                signature.rows.rows() == order &&
                signature.rows.cols() == ordered_rows.cols() &&
                signature.rows == ordered_rows;
            if (reuse_factor) {
                const Eigen::VectorXd noise = permuteTrainingVector(
                    lik_gaussian->evaluateTrainingVariance(x));
                const Eigen::VectorXd constant =
                    permuteTrainingVector(detail::constantCovarianceUpdate(
                        const_cov_fun.get(), x_ind));
                reuse_factor =
                    noise == signature.noise && constant == signature.constant;
            }
#ifdef GPR_LINALG_KOKKOS
        }
#endif
    }
#ifdef GPR_LINALG_SCALAPACK
    if (collective) {
        const auto context = backend().mpi();
        int reusable = reuse_factor ? 1 : 0;
        if (context.is_distributed())
            MPI_Allreduce(MPI_IN_PLACE, &reusable, 1, MPI_INT, MPI_MIN,
                          context.comm);
        if (context.is_distributed())
            MPI_Allreduce(MPI_IN_PLACE, excluded.data(),
                          static_cast<int>(n_obs), MPI_INT, MPI_MIN,
                          context.comm);
        reuse_factor = reusable != 0;
    }
#else
    (void)collective;
#endif
    // The local factor is taken in observation-major order, so that the
    // rows of geometry j are the contiguous block [j b, (j + 1) b),
    // b = dim + 1. With C' = Q C Q^T = L' L'^T the precision block is
    //   E_j^T C^-1 E_j = V_j^T V_j,   L'[s:, s:] V_j = [I_b; 0],  s = j b,
    // because L'^-1 e_c vanishes above row c. Each block then costs a
    // solve on the trailing (order - s) rows instead of all of them, and
    // the blocks together cost order^3 / 3 rather than order^3.
    // (scripts/derive_band_influence_trailing_blocks.py checks the identity.)
    EigenMatrix local_lower;
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>
        observation_major;
    // A collective call shares the covariance blocks out across the ranks;
    // the disjoint exact sum returns the single-rank matrix to every rank.
    bool collective_assembly = false;
#ifdef GPR_LINALG_SCALAPACK
    collective_assembly = collective && backend().mpi().is_distributed();
#endif
    if (!reuse_factor) {
        if (order != n_obs * block) return false;
        EigenMatrix covariance;
        evaluateTrainingCovarianceMatrix(
            x, x_ind, covariance, /*serial_per_rank=*/!collective_assembly);
        if (covariance.rows() != order) return false;
        // Channel-major row j + b n_obs is observation-major row j b + b.
        observation_major.resize(order);
        for (Eigen::Index j = 0; j < n_obs; ++j)
            for (Eigen::Index b = 0; b < block; ++b)
                observation_major.indices()(j + b * n_obs) =
                    static_cast<int>(j * block + b);
        // Q C Q^T, lower triangle only (the factorization and every solve
        // read no other entry). Each target column gathers contiguous
        // channel segments of one source column.
        local_lower = EigenMatrix::Zero(order, order);
        for (Eigen::Index j = 0; j < n_obs; ++j) {
            for (Eigen::Index b = 0; b < block; ++b) {
                const Eigen::Index target = j * block + b;
                const double* source = covariance.col(j + b * n_obs).data();
                double* column = local_lower.col(target).data();
                for (Eigen::Index channel = 0; channel < block; ++channel) {
                    const double* segment = source + channel * n_obs;
                    // Rows j' block + channel at or below the diagonal.
                    const Eigen::Index first =
                        target > channel
                            ? (target - channel + block - 1) / block
                            : 0;
                    for (Eigen::Index row = first; row < n_obs; ++row)
                        column[row * block + channel] = segment[row];
                }
            }
        }
        covariance.resize(0, 0);
        if (jitter_sigma2 > 0.0)
            local_lower.diagonal().array() += jitter_sigma2;
        const Eigen::LLT<Eigen::Ref<EigenMatrix>> factor(local_lower);
        if (factor.info() != Eigen::Success) return false;
    } else {
        ++band_influence_factor_reuses_for_testing_;
    }
    influence = Eigen::VectorXd::Constant(
        n_obs, std::numeric_limits<double>::infinity());
    if (removal_norm != nullptr) *removal_norm = influence;
    if (excluded.minCoeff() != 0) return true;
    const auto whiten = [&](EigenMatrix rhs) -> EigenMatrix {
        if (reuse_factor) {
            EigenMatrix rhs_perm = permuteTrainingRows(rhs);
            if (rigid_deflation_.isActiveForFullOrder(rhs_perm.rows()))
                rhs_perm = rigid_deflation_.projectRows(rhs_perm);
            return trainingSolver().whitenColumns(rhs_perm);
        }
        rhs = observation_major * rhs;
        local_lower.template triangularView<Eigen::Lower>().solveInPlace(rhs);
        return rhs;
    };
    const auto solve = [&](const EigenMatrix& rhs) -> EigenMatrix {
        if (reuse_factor && rigid_deflation_.isActiveForFullOrder(rhs.rows())) {
            EigenMatrix rhs_perm = permuteTrainingRows(rhs);
            EigenMatrix rhs_proj = rigid_deflation_.projectRows(rhs_perm);
            EigenMatrix solved_r = trainingSolver().solveColumns(rhs_proj);
            EigenMatrix result =
                rigid_deflation_.liftSolvedColumns(rhs_perm, solved_r);
            if (hasTrainingPermutation())
                result =
                    gpr::unpermuteMatrixRows(result, training_permutation_);
            return result;
        }
        EigenMatrix result = whiten(rhs);
        if (reuse_factor) {
            result = trainingSolver().unwhitenColumns(result);
            if (hasTrainingPermutation())
                result =
                    gpr::unpermuteMatrixRows(result, training_permutation_);
        } else {
            local_lower.transpose()
                .template triangularView<Eigen::Upper>()
                .solveInPlace(result);
            result = observation_major.transpose() * result;
        }
        return result;
    };
    const Eigen::VectorXd alpha = solve(y);

    // Band queries on the energy channel and every Cartesian force
    // channel. Channel 0 is the energy; channel c = 1..dim is the
    // derivative along Cartesian coordinate c - 1, the same trailing
    // column assembleMatrixOfRepetitiveCoordinates writes.
    const Eigen::Index n_band = band_positions.rows();
    const Eigen::Index n_queries = n_band * block;
    EigenMatrix xq(n_queries, dim + 1);
    Eigen::VectorXd xq_ind(n_queries);
    for (Eigen::Index channel = 0; channel < block; ++channel) {
        const Eigen::Index row0 = channel * n_band;
        xq.middleRows(row0, n_band).leftCols(dim) = band_positions;
        xq.middleRows(row0, n_band)
            .col(dim)
            .setConstant(static_cast<double>(channel));
        xq_ind.segment(row0, n_band).setConstant(static_cast<double>(channel));
    }
    EigenMatrix K_qt;
    evaluateCovarianceMatrix(xq, x, xq_ind, x_ind, K_qt,
                             /*serial_per_rank=*/true);
    if (K_qt.rows() != n_queries || K_qt.cols() != order) return false;

    const EigenMatrix W = solve(K_qt.transpose()).transpose();
    // Only one geometry's precision block is needed at a time:
    // E_j^T C^-1 E_j = (L^-1 E_j)^T (L^-1 E_j). Streaming these
    // right-hand sides bounds scratch storage by order * (dim + 1).
    EigenMatrix columns;
    if (reuse_factor) columns = EigenMatrix::Zero(order, block);

    // The local factor is replicated, so the geometries can be shared out:
    // each one's precision block, and everything derived from it, is
    // computed whole by a single rank, and a minimum against +inf on the
    // others hands the values back unchanged. The distributed factor's
    // solves are collective and stay on every rank.
    int owner_rank = 0, owners = 1;
#ifdef GPR_LINALG_SCALAPACK
    const bool share_geometries = !reuse_factor && collective_assembly;
    if (share_geometries) {
        owner_rank = backend().mpi().rank;
        owners = backend().mpi().nprocs;
    }
#endif

    Eigen::VectorXi idx(block);
    EigenMatrix gram(block, block);
    Eigen::VectorXd alpha_block(block);
    for (Eigen::Index j = 0; j < n_obs; ++j) {
        if (excluded(j)) continue;
        if (j % owners != owner_rank) continue;
        for (Eigen::Index b = 0; b < block; ++b)
            idx(b) = static_cast<int>(j + b * n_obs);
        for (Eigen::Index r = 0; r < block; ++r)
            alpha_block(r) = alpha(idx(r));
        EigenMatrix block_whitened;
        if (reuse_factor) {
            columns.setZero();
            for (Eigen::Index r = 0; r < block; ++r)
                columns(idx(r), r) = 1.0;
            block_whitened = whiten(columns);
        } else {
            const Eigen::Index first = j * block;
            const Eigen::Index trailing = order - first;
            block_whitened = EigenMatrix::Zero(trailing, block);
            block_whitened.topRows(block).setIdentity();
            local_lower.bottomRightCorner(trailing, trailing)
                .template triangularView<Eigen::Lower>()
                .solveInPlace(block_whitened);
        }
        gram.noalias() = block_whitened.transpose() * block_whitened;
        if (reuse_factor && rigid_deflation_.isActiveForFullOrder(order)) {
            const EigenMatrix cols_perm = permuteTrainingRows(columns);
            for (Eigen::Index i = 0; i < rigid_deflation_.num_geometries; ++i) {
                const auto& blk =
                    rigid_deflation_.blocks[static_cast<std::size_t>(i)];
                if (blk.rigid_modes <= 0) continue;
                const auto g_block = cols_perm.middleRows(
                    blk.full_row_offset + 1, blk.full_grad_dim);
                if (g_block.isZero(0.0)) continue;
                const EigenMatrix r_proj = blk.R.transpose() * g_block;
                gram.noalias() += (1.0 / blk.grad_noise_variance) *
                                  (r_proj.transpose() * r_proj);
            }
        }
        const Eigen::LDLT<EigenMatrix> gram_solver(gram);
        if (gram_solver.info() != Eigen::Success) {
            // Undecidable: never prune on a failed downdate.
            influence(j) = std::numeric_limits<double>::infinity();
            continue;
        }
        const Eigen::VectorXd u = gram_solver.solve(alpha_block);
        if (removal_norm != nullptr) {
            // mu - mu_{-J} = k(., X) P E_J u has squared kernel norm
            // u^T (E_J^T P E_J) u = alpha_J^T u.
            const double squared = alpha_block.dot(u);
            if (std::isfinite(squared))
                (*removal_norm)(j) = std::sqrt(std::max(squared, 0.0));
        }
        double worst = 0.0;
        Eigen::VectorXd w_j(block);
        for (Eigen::Index i = 0; i < n_queries; ++i) {
            double shift = 0.0;
            for (Eigen::Index r = 0; r < block; ++r) {
                w_j(r) = W(i, idx(r));
                shift += w_j(r) * u(r);
            }
            worst = std::max(worst, std::abs(shift));
            // Variance inflation at this band point, as a standard
            // deviation so it shares the noise-sigma yardstick with the
            // mean shift. The form is non-negative by construction; a
            // negative value is a broken factorization, not a sharper
            // posterior, so it is treated as undecidable.
            const double var_gain = w_j.dot(gram_solver.solve(w_j));
            if (!std::isfinite(var_gain)) {
                worst = std::numeric_limits<double>::infinity();
                break;
            }
            if (var_gain > 0.0) {
                worst = std::max(worst, std::sqrt(var_gain));
            }
        }
        influence(j) = std::isfinite(worst)
                           ? worst
                           : std::numeric_limits<double>::infinity();
    }
#ifdef GPR_LINALG_SCALAPACK
    if (share_geometries) {
        const auto context = backend().mpi();
        MPI_Allreduce(MPI_IN_PLACE, influence.data(), static_cast<int>(n_obs),
                      MPI_DOUBLE, MPI_MIN, context.comm);
        if (removal_norm != nullptr)
            MPI_Allreduce(MPI_IN_PLACE, removal_norm->data(),
                          static_cast<int>(n_obs), MPI_DOUBLE, MPI_MIN,
                          context.comm);
    }
#endif
    return true;
}

bool GaussianProcessRegression::selectCeilingEvictions(
    const Observation& observation, Eigen::Index count,
    const std::vector<char>& protected_rows,
    std::vector<Eigen::Index>& evicted_rows, bool collective)
{
    evicted_rows.clear();
    if (count <= 0) return true;

    const Eigen::Index n_obs = observation.R.rows();
    const Eigen::Index dim = observation.R.cols();
    if (n_obs == 0 || dim == 0 || observation.E.size() != n_obs ||
        observation.G.rows() != n_obs || observation.G.cols() != dim ||
        (!protected_rows.empty() &&
         protected_rows.size() != static_cast<std::size_t>(n_obs))) {
        return false;
    }
    const Eigen::Index block = dim + 1;

    Eigen::VectorXi excluded = Eigen::VectorXi::Zero(n_obs);
    for (std::size_t row = 0; row < protected_rows.size(); ++row)
        excluded(static_cast<Eigen::Index>(row)) = protected_rows[row] != 0;
#ifdef GPR_LINALG_SCALAPACK
    if (collective) {
        const auto context = backend().mpi();
        if (context.is_distributed())
            MPI_Allreduce(MPI_IN_PLACE, excluded.data(),
                          static_cast<int>(n_obs), MPI_INT, MPI_MIN,
                          context.comm);
    }
#else
    (void)collective;
#endif
    Eigen::Index available = 0;
    for (Eigen::Index row = 0; row < n_obs; ++row)
        if (excluded(row) == 0) ++available;
    if (available == 0) return true;
    const Eigen::Index target = std::min(count, available);

    // Helper: compute exact removal_norm for a single observation set without
    // forming band queries (K_qt / W). Reuses the live Cholesky factor when
    // available (same contract as observationBandInfluence).
    const auto computeSingleStepRemovalNorms =
        [&](const Observation& obs, const Eigen::VectorXi& excl,
            Eigen::VectorXd& removal_norm) -> bool {
        const Eigen::Index m_obs = obs.R.rows();
        aux::AuxiliaryFunctionality aux_func;
        EigenMatrix x;
        Eigen::VectorXd x_ind;
        aux_func.assembleMatrixOfRepetitiveCoordinates(obs.R, x, x_ind);
        Eigen::VectorXd y;
        aux_func.assembleVectorFromEnergyAndGradient(obs, y);
        subtractPriorMeanFromTargets(obs.R, obs.E.size(), y);
        standardizeTargets(y, obs.E.size());

        const Eigen::Index order = y.size();
        bool reuse_factor = !use_hssvd_backend_ && !active_posterior_ &&
                            !use_correction_ && sexpat_cov_func != nullptr &&
                            lik_gaussian != nullptr &&
                            !sexpat_cov_func->usesManifoldChart() &&
                            !sexpat_cov_func->usesGeodesicHeatKernel() &&
                            hasTrainingCholeskyFactor(order);
        if (reuse_factor) {
            const EigenMatrix ordered_rows = permuteTrainingRows(x);
#ifdef GPR_LINALG_KOKKOS
            if (hasDevicePosterior()) {
                const auto& lengths = sexpat_cov_func->getLengthScaleRef();
                reuse_factor = device_posterior_->matchesTraining(
                    ordered_rows, permuteTrainingVector(x_ind),
                    lik_gaussian->evaluateTrainingVariance(ordered_rows),
                    Eigen::Map<const Eigen::VectorXd>(lengths.data(),
                                                      lengths.size()),
                    sexpat_cov_func->getMagnSigma2(),
                    const_cov_fun->getConstSigma2(),
                    kernelNuggetCoefficient(order), jitter_sigma2);
            } else {
#endif
#ifdef GPR_LINALG_SCALAPACK
                const auto& signature =
                    scalapack_state_->distributed_factor_signature;
                reuse_factor =
                    (collective || !backend().mpi().is_distributed()) &&
                    signature.jitter == 0.0 &&
                    signature.configured_jitter == jitter_sigma2 &&
                    detail::sameSexpatGeometry(
                        signature.kernel_configuration,
                        sexpat_cov_func->getConfInfo(),
                        signature.far_field_radius,
                        sexpat_cov_func->farFieldRadius());
#else
            const auto& signature = serial_factor_signature_;
            reuse_factor =
                signature.valid && signature.indices.size() == x_ind.size() &&
                signature.jitter_sigma2 == jitter_sigma2 &&
                !signature.manifold_chart && !signature.geodesic_heat &&
                signature.indices == permuteTrainingVector(x_ind) &&
                detail::sameSexpatGeometry(signature.kernel_geometry,
                                           sexpat_cov_func->getConfInfo(),
                                           signature.far_field_radius,
                                           sexpat_cov_func->farFieldRadius());
#endif
                reuse_factor =
                    reuse_factor && signature.valid &&
                    signature.nugget_coefficient ==
                        kernelNuggetCoefficient(order) &&
                    signature.theta == sexpat_cov_func->combineParameters() &&
                    signature.rows.rows() == order &&
                    signature.rows.cols() == ordered_rows.cols() &&
                    signature.rows == ordered_rows;
                if (reuse_factor) {
                    const Eigen::VectorXd noise = permuteTrainingVector(
                        lik_gaussian->evaluateTrainingVariance(x));
                    const Eigen::VectorXd constant =
                        permuteTrainingVector(detail::constantCovarianceUpdate(
                            const_cov_fun.get(), x_ind));
                    reuse_factor = noise == signature.noise &&
                                   constant == signature.constant;
                }
#ifdef GPR_LINALG_KOKKOS
            }
#endif
        }
#ifdef GPR_LINALG_SCALAPACK
        if (collective) {
            const auto context = backend().mpi();
            int reusable = reuse_factor ? 1 : 0;
            if (context.is_distributed())
                MPI_Allreduce(MPI_IN_PLACE, &reusable, 1, MPI_INT, MPI_MIN,
                              context.comm);
            reuse_factor = reusable != 0;
        }
#endif
        EigenMatrix local_lower;
        Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>
            observation_major;
        bool collective_assembly = false;
#ifdef GPR_LINALG_SCALAPACK
        collective_assembly = collective && backend().mpi().is_distributed();
#endif
        if (!reuse_factor) {
            if (order != m_obs * block) return false;
            EigenMatrix covariance;
            evaluateTrainingCovarianceMatrix(
                x, x_ind, covariance,
                /*serial_per_rank=*/!collective_assembly);
            if (covariance.rows() != order) return false;
            observation_major.resize(order);
            for (Eigen::Index j = 0; j < m_obs; ++j)
                for (Eigen::Index b = 0; b < block; ++b)
                    observation_major.indices()(j + b * m_obs) =
                        static_cast<int>(j * block + b);
            local_lower = EigenMatrix::Zero(order, order);
            for (Eigen::Index j = 0; j < m_obs; ++j) {
                for (Eigen::Index b = 0; b < block; ++b) {
                    const Eigen::Index target_col = j * block + b;
                    const double* source = covariance.col(j + b * m_obs).data();
                    double* column = local_lower.col(target_col).data();
                    for (Eigen::Index channel = 0; channel < block; ++channel) {
                        const double* segment = source + channel * m_obs;
                        const Eigen::Index first =
                            target_col > channel
                                ? (target_col - channel + block - 1) / block
                                : 0;
                        for (Eigen::Index row = first; row < m_obs; ++row)
                            column[row * block + channel] = segment[row];
                    }
                }
            }
            covariance.resize(0, 0);
            if (jitter_sigma2 > 0.0)
                local_lower.diagonal().array() += jitter_sigma2;
            const Eigen::LLT<Eigen::Ref<EigenMatrix>> factor(local_lower);
            if (factor.info() != Eigen::Success) return false;
        } else {
            ++band_influence_factor_reuses_for_testing_;
        }

        removal_norm = Eigen::VectorXd::Constant(
            m_obs, std::numeric_limits<double>::infinity());
        if (excl.minCoeff() != 0) return true;

        const auto whiten = [&](EigenMatrix rhs) -> EigenMatrix {
            if (reuse_factor) {
                EigenMatrix rhs_perm = permuteTrainingRows(rhs);
                if (rigid_deflation_.isActiveForFullOrder(rhs_perm.rows()))
                    rhs_perm = rigid_deflation_.projectRows(rhs_perm);
                return trainingSolver().whitenColumns(rhs_perm);
            }
            rhs = observation_major * rhs;
            local_lower.template triangularView<Eigen::Lower>().solveInPlace(
                rhs);
            return rhs;
        };
        const auto solve = [&](const EigenMatrix& rhs) -> EigenMatrix {
            if (reuse_factor &&
                rigid_deflation_.isActiveForFullOrder(rhs.rows())) {
                EigenMatrix rhs_perm = permuteTrainingRows(rhs);
                EigenMatrix rhs_proj = rigid_deflation_.projectRows(rhs_perm);
                EigenMatrix solved_r = trainingSolver().solveColumns(rhs_proj);
                EigenMatrix result =
                    rigid_deflation_.liftSolvedColumns(rhs_perm, solved_r);
                if (hasTrainingPermutation())
                    result =
                        gpr::unpermuteMatrixRows(result, training_permutation_);
                return result;
            }
            EigenMatrix result = whiten(rhs);
            if (reuse_factor) {
                result = trainingSolver().unwhitenColumns(result);
                if (hasTrainingPermutation())
                    result =
                        gpr::unpermuteMatrixRows(result, training_permutation_);
            } else {
                local_lower.transpose()
                    .template triangularView<Eigen::Upper>()
                    .solveInPlace(result);
                result = observation_major.transpose() * result;
            }
            return result;
        };
        const Eigen::VectorXd alpha = solve(y);

        EigenMatrix columns;
        if (reuse_factor) columns = EigenMatrix::Zero(order, block);

        int owner_rank = 0, owners = 1;
#ifdef GPR_LINALG_SCALAPACK
        const bool share_geometries = !reuse_factor && collective_assembly;
        if (share_geometries) {
            owner_rank = backend().mpi().rank;
            owners = backend().mpi().nprocs;
        }
#endif
        Eigen::VectorXi idx(block);
        EigenMatrix gram(block, block);
        Eigen::VectorXd alpha_block(block);
        for (Eigen::Index j = 0; j < m_obs; ++j) {
            if (excl(j)) continue;
            if (j % owners != owner_rank) continue;
            for (Eigen::Index b = 0; b < block; ++b)
                idx(b) = static_cast<int>(j + b * m_obs);
            for (Eigen::Index r = 0; r < block; ++r)
                alpha_block(r) = alpha(idx(r));
            EigenMatrix block_whitened;
            if (reuse_factor) {
                columns.setZero();
                for (Eigen::Index r = 0; r < block; ++r)
                    columns(idx(r), r) = 1.0;
                block_whitened = whiten(columns);
            } else {
                const Eigen::Index first = j * block;
                const Eigen::Index trailing = order - first;
                block_whitened = EigenMatrix::Zero(trailing, block);
                block_whitened.topRows(block).setIdentity();
                local_lower.bottomRightCorner(trailing, trailing)
                    .template triangularView<Eigen::Lower>()
                    .solveInPlace(block_whitened);
            }
            gram.noalias() = block_whitened.transpose() * block_whitened;
            if (reuse_factor && rigid_deflation_.isActiveForFullOrder(order)) {
                const EigenMatrix cols_perm = permuteTrainingRows(columns);
                for (Eigen::Index i = 0; i < rigid_deflation_.num_geometries;
                     ++i) {
                    const auto& blk =
                        rigid_deflation_.blocks[static_cast<std::size_t>(i)];
                    if (blk.rigid_modes <= 0) continue;
                    const auto g_block = cols_perm.middleRows(
                        blk.full_row_offset + 1, blk.full_grad_dim);
                    if (g_block.isZero(0.0)) continue;
                    const EigenMatrix r_proj = blk.R.transpose() * g_block;
                    gram.noalias() += (1.0 / blk.grad_noise_variance) *
                                      (r_proj.transpose() * r_proj);
                }
            }
            const Eigen::LDLT<EigenMatrix> gram_solver(gram);
            if (gram_solver.info() != Eigen::Success) continue;
            const Eigen::VectorXd u = gram_solver.solve(alpha_block);
            const double squared = alpha_block.dot(u);
            if (std::isfinite(squared))
                removal_norm(j) = std::sqrt(std::max(squared, 0.0));
        }
#ifdef GPR_LINALG_SCALAPACK
        if (share_geometries) {
            const auto context = backend().mpi();
            MPI_Allreduce(MPI_IN_PLACE, removal_norm.data(),
                          static_cast<int>(m_obs), MPI_DOUBLE, MPI_MIN,
                          context.comm);
        }
#endif
        return true;
    };

    // Single eviction or count-dependent principled nugget: step sequentially
    // using the exact single-step norm path (no K_qt / W).
    if (target == 1 || principled_nugget_) {
        Observation working = observation;
        Eigen::VectorXi working_excl = excluded;
        std::vector<Eigen::Index> orig_index(static_cast<std::size_t>(n_obs));
        for (Eigen::Index i = 0; i < n_obs; ++i)
            orig_index[static_cast<std::size_t>(i)] = i;
        const auto erase_working = [&](Eigen::Index row) {
            const Eigen::Index cur = working.R.rows();
            const Eigen::Index keep = cur - 1;
            const auto drop_row = [&](auto& mat) {
                if (row + 1 < cur)
                    mat.middleRows(row, keep - row) =
                        mat.bottomRows(keep - row).eval();
                mat.conservativeResize(keep, Eigen::NoChange);
            };
            drop_row(working.R);
            drop_row(working.G);
            if (working.E.rows() == 1 && working.E.cols() == cur) {
                if (row + 1 < cur)
                    working.E.middleCols(row, keep - row) =
                        working.E.rightCols(keep - row).eval();
                working.E.conservativeResize(Eigen::NoChange, keep);
            } else if (working.E.rows() == cur) {
                drop_row(working.E);
            }
            if (row + 1 < cur)
                working_excl.segment(row, keep - row) =
                    working_excl.tail(keep - row).eval();
            working_excl.conservativeResize(keep);
            orig_index.erase(orig_index.begin() + row);
        };

        for (Eigen::Index step = 0; step < target; ++step) {
            Eigen::VectorXd norms;
            if (!computeSingleStepRemovalNorms(working, working_excl, norms) ||
                norms.size() != working.R.rows()) {
                return step > 0;
            }
            Eigen::Index least = -1;
            for (Eigen::Index row = 0; row < norms.size(); ++row) {
                if (working_excl(row) || !std::isfinite(norms(row))) continue;
                if (least < 0 || norms(row) < norms(least)) least = row;
            }
            if (least < 0) break;
            evicted_rows.push_back(orig_index[static_cast<std::size_t>(least)]);
            if (step + 1 < target) erase_working(least);
        }
        return !evicted_rows.empty();
    }

    // Multi-eviction exact block Schur-complement path (!principled_nugget_):
    // Removing geometry J leaves C_{AA} an exact principal submatrix of C, so
    //   P_{-J}     = P_{AA} - P_{AJ} P_{JJ}^{-1} P_{JA},
    //   alpha_{-J} = alpha_A - P_{AJ} P_{JJ}^{-1} alpha_J
    // matches re-assembling and re-factorizing C_{AA} after every eviction.
    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, x, x_ind);
    Eigen::VectorXd y;
    aux_func.assembleVectorFromEnergyAndGradient(observation, y);
    subtractPriorMeanFromTargets(observation.R, observation.E.size(), y);
    standardizeTargets(y, observation.E.size());

    const Eigen::Index order = y.size();
    if (order != n_obs * block) return false;

    bool collective_assembly = false;
#ifdef GPR_LINALG_SCALAPACK
    collective_assembly = collective && backend().mpi().is_distributed();
#endif
    EigenMatrix covariance;
    evaluateTrainingCovarianceMatrix(x, x_ind, covariance,
                                     /*serial_per_rank=*/!collective_assembly);
    if (covariance.rows() != order) return false;

    // Permute covariance and y into observation-major order [j * block + b].
    EigenMatrix local_lower = EigenMatrix::Zero(order, order);
    Eigen::VectorXd y_obs(order);
    for (Eigen::Index j = 0; j < n_obs; ++j) {
        for (Eigen::Index b = 0; b < block; ++b) {
            const Eigen::Index target_col = j * block + b;
            y_obs(target_col) = y(j + b * n_obs);
            const double* source = covariance.col(j + b * n_obs).data();
            double* column = local_lower.col(target_col).data();
            for (Eigen::Index channel = 0; channel < block; ++channel) {
                const double* segment = source + channel * n_obs;
                const Eigen::Index first =
                    target_col > channel
                        ? (target_col - channel + block - 1) / block
                        : 0;
                for (Eigen::Index row = first; row < n_obs; ++row)
                    column[row * block + channel] = segment[row];
            }
        }
    }
    covariance.resize(0, 0);
    if (jitter_sigma2 > 0.0) local_lower.diagonal().array() += jitter_sigma2;

    const Eigen::LLT<Eigen::Ref<EigenMatrix>> factor(local_lower);
    if (factor.info() != Eigen::Success) return false;

    // Exact alpha = C^{-1} y in observation-major order via Cholesky solves.
    Eigen::VectorXd alpha_obs = y_obs;
    local_lower.template triangularView<Eigen::Lower>().solveInPlace(alpha_obs);
    local_lower.transpose()
        .template triangularView<Eigen::Upper>()
        .solveInPlace(alpha_obs);

    // Exact precision matrix P = L^{-T} L^{-1} in observation-major order.
    EigenMatrix inv_lower = EigenMatrix::Identity(order, order);
    local_lower.template triangularView<Eigen::Lower>().solveInPlace(inv_lower);
    local_lower.resize(0, 0);
    EigenMatrix precision = EigenMatrix::Zero(order, order);
    precision.template selfadjointView<Eigen::Lower>().rankUpdate(
        inv_lower.transpose());
    inv_lower.resize(0, 0);
    precision.template triangularView<Eigen::StrictlyUpper>() =
        precision.transpose().template triangularView<Eigen::StrictlyUpper>();

    std::vector<Eigen::Index> active_rows(static_cast<std::size_t>(n_obs));
    for (Eigen::Index j = 0; j < n_obs; ++j)
        active_rows[static_cast<std::size_t>(j)] = j;

    Eigen::Index m = n_obs;
    EigenMatrix gram(block, block);
    EigenMatrix swap_buf;
    for (Eigen::Index step = 0; step < target; ++step) {
        Eigen::Index best_pos = -1;
        Eigen::Index best_orig = -1;
        double best_norm = std::numeric_limits<double>::infinity();

        for (Eigen::Index pos = 0; pos < m; ++pos) {
            const Eigen::Index orig =
                active_rows[static_cast<std::size_t>(pos)];
            if (excluded(orig)) continue;
            const Eigen::Index off = pos * block;
            gram = precision.block(off, off, block, block);
            gram = 0.5 * (gram + gram.transpose());
            const Eigen::LDLT<EigenMatrix> gram_solver(gram);
            if (gram_solver.info() != Eigen::Success) continue;
            const auto alpha_block = alpha_obs.segment(off, block);
            const Eigen::VectorXd u = gram_solver.solve(alpha_block);
            const double squared = alpha_block.dot(u);
            if (!std::isfinite(squared)) continue;
            const double norm = std::sqrt(std::max(squared, 0.0));
            if (best_pos < 0 || norm < best_norm ||
                (norm == best_norm && orig < best_orig)) {
                best_pos = pos;
                best_orig = orig;
                best_norm = norm;
            }
        }
        if (best_pos < 0) break;
        evicted_rows.push_back(best_orig);
        if (step + 1 >= target) break;

        // Swap evicted block to the tail slot [m - 1] for contiguous BLAS-3
        // Schur complement downdate on P[0:r, 0:r] and alpha[0:r].
        const Eigen::Index last = m - 1;
        const Eigen::Index active_order = m * block;
        if (best_pos != last) {
            const Eigen::Index a_off = best_pos * block;
            const Eigen::Index b_off = last * block;
            swap_buf = precision.block(a_off, 0, block, active_order);
            precision.block(a_off, 0, block, active_order) =
                precision.block(b_off, 0, block, active_order);
            precision.block(b_off, 0, block, active_order) = swap_buf;

            swap_buf = precision.block(0, a_off, active_order, block);
            precision.block(0, a_off, active_order, block) =
                precision.block(0, b_off, active_order, block);
            precision.block(0, b_off, active_order, block) = swap_buf;

            const Eigen::VectorXd tmp_a = alpha_obs.segment(a_off, block);
            alpha_obs.segment(a_off, block) = alpha_obs.segment(b_off, block);
            alpha_obs.segment(b_off, block) = tmp_a;

            std::swap(active_rows[static_cast<std::size_t>(best_pos)],
                      active_rows[static_cast<std::size_t>(last)]);
        }

        const Eigen::Index r = last * block;
        gram = precision.block(r, r, block, block);
        gram = 0.5 * (gram + gram.transpose());
        const Eigen::LDLT<EigenMatrix> pjj_solver(gram);
        if (pjj_solver.info() != Eigen::Success) break;

        const auto p_aj = precision.block(0, r, r, block);
        const Eigen::VectorXd u_evict =
            pjj_solver.solve(alpha_obs.segment(r, block));
        alpha_obs.head(r).noalias() -= p_aj * u_evict;

        const EigenMatrix t_ja = pjj_solver.solve(p_aj.transpose());
        precision.topLeftCorner(r, r).noalias() -= p_aj * t_ja;
        active_rows.pop_back();
        --m;
    }
    return !evicted_rows.empty();
}

void GaussianProcessRegression::optimizeChemistryFactorized(
    const Observation& observation)
{
    const Eigen::VectorXd fallback_parameters =
        sexpat_cov_func->combineParameters();
    const auto stopForWallClock = [&]() {
        if (!wallClockLimitReached()) return false;
        failedOptimizer = true;
        last_fit_stop_reason_ = "wall-clock limit";
        setParameters(fallback_parameters);
        return true;
    };
    if (stopForWallClock()) return;
    // Chemistry-constrained ARD: per-pairtype lengthscale RATIOS come
    // from the descriptor spreads (the same quantity the SCG seed and
    // the MAP ls-prior anchor use), leaving a global scale s as the
    // only lengthscale degree of freedom. For each s on a warm-centered
    // log grid the (prefactor, noise) subproblem is solved exactly by
    // the factorized likelihood on one eigendecomposition, so a full
    // refit costs a handful of factorizations instead of an SCG
    // trajectory's tens of them, and the pairtype ratios cannot churn
    // between refits (the sloppy-valley magnitude/lengthscale swings
    // die structurally).
    // Fallbacks route to the SCG core directly (never back through
    // optimize(), which dispatches here when the mode is enabled).
    Eigen::VectorXd ratio;
    if (!computePairtypeDescriptorScale(observation.R, atoms_config, ratio) ||
        ratio.size() == 0 || !(ratio.minCoeff() > 0.0)) {
        performHyperparameterOptimization(observation);
        return;
    }
    FieldMatrixd& ls = sexpat_cov_func->getLengthScaleRef();
    if (ls.size() == 0) {
        performHyperparameterOptimization(observation);
        return;
    }
    // Normalize ratios to geometric mean 1 so s carries the scale.
    const Eigen::VectorXd log_ratio = ratio.array().log();
    const double log_gm = log_ratio.mean();
    const Eigen::VectorXd unit_ratio = (log_ratio.array() - log_gm).exp();

    // Warm start: current fitted geometric-mean lengthscale, or the
    // descriptor scale itself on a cold model.
    double s_center = std::exp(log_gm);
    if (ls.size() > 0 && (ls.array() > 0.0).all()) {
        s_center =
            std::exp(Eigen::Map<const Eigen::ArrayXd>(ls.data(), ls.size())
                         .log()
                         .mean());
    }

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, opt_R_matrix,
                                                   opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(observation,
                                                 opt_energy_and_gradient);
    subtractPriorMeanFromTargets(observation.R, observation.E.size(),
                                 opt_energy_and_gradient);
    standardizeTargets(opt_energy_and_gradient, observation.E.size());

    const auto fillLengthscales = [&](double s) {
        Eigen::Index k = 0;
        for (Eigen::Index r = 0; r < ls.rows(); ++r) {
            for (Eigen::Index c = 0; c < ls.cols(); ++c) {
                const Eigen::Index pt = ls.cols() > 1 ? c : r;
                const double ratio_pt =
                    pt < unit_ratio.size() ? unit_ratio(pt) : 1.0;
                ls(r, c) = s * ratio_pt;
                ++k;
            }
        }
        (void)k;
    };

    // 7-point log grid, half-decade span around the warm center: the
    // NLML in s is unimodal over far wider ranges in practice, and the
    // cadence keeps consecutive optima close.
    constexpr int kGridPoints = 7;
    constexpr double kLogSpan = 0.5 * 2.302585092994046;  // half a decade
    struct GridCandidate {
        double s = 0.0;
        double prefactor = 0.0;
        double noise = 0.0;
        double nlml = std::numeric_limits<double>::infinity();
    };
    std::vector<GridCandidate> candidates;
    candidates.reserve(kGridPoints);
    for (int g = 0; g < kGridPoints; ++g) {
        if (stopForWallClock()) return;
        const double t = kGridPoints > 1
                             ? -1.0 + 2.0 * static_cast<double>(g) /
                                          static_cast<double>(kGridPoints - 1)
                             : 0.0;
        const double s = s_center * std::exp(t * kLogSpan);
        fillLengthscales(s);
        const ProfiledKernelScale scale = profileUnitKernelScale(
            *this, opt_R_matrix, opt_R_indices, opt_energy_and_gradient);
        if (!scale.ok) continue;
        // noise is the observation variance sf2 * rho, not the ratio rho.
        candidates.push_back({s, scale.signal, scale.noise, scale.nlml});
    }
    if (candidates.empty()) {
        performHyperparameterOptimization(observation);
        return;
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const GridCandidate& a, const GridCandidate& b) {
                  return a.nlml < b.nlml;
              });

    // Physics-informed selection (constrained empirical Bayes): among
    // the top NLML candidates, reject those whose posterior energy
    // profile along the collocation path (the live band, the discrete
    // IRC) oscillates. A single-barrier valley profile has total
    // variation ~ 2x its range; a churned-lengthscale posterior
    // wiggles and its TV blows past that. The bound is scale-free, so
    // there is no penalty weight to tune; if every candidate fails the
    // filter, pure NLML decides (the filter constrains, never
    // invents).
    // Derived filter (scripts/derive_chem_factorized_hyper.py): a
    // piecewise-monotone profile with at most B barriers satisfies
    // TV <= 2 B range exactly, and predictive noise sigma_i moves the
    // measured TV by at most sigma_TV = sum_i (sigma_i + sigma_{i-1}).
    // Reject a candidate only when its profile exceeds the B-barrier
    // bound SIGNIFICANTLY: TV - 2 B range > sigma_TV. At low data the
    // predictive sigmas are large, sigma_TV dominates, and the filter
    // self-disables; no separate low-data guard exists.
    // kMaxBarriers = 2 is a chemistry assumption (one intermediate
    // along the band), not a tuning constant.
    auto bandProfileAccepted = [&](const GridCandidate& c) {
        if (wallClockLimitReached()) return false;
        if (physics_collocation_path_.rows() < 4) return true;
        fillLengthscales(c.s);
        sexpat_cov_func->setMagnSigma2(c.prefactor);
        lik_gaussian->setSigma2(c.noise);
        sigma2 = trainingToPhysicalNoiseVariance(c.noise);
        updateModelWithFullData(observation);
        const Eigen::Index m = physics_collocation_path_.rows();
        Eigen::VectorXd profile(m);
        Eigen::VectorXd sigma(m);
        for (Eigen::Index i = 0; i < m; ++i) {
            if (wallClockLimitReached()) return false;
            gpr::Observation probe;
            probe.R.resize(1, physics_collocation_path_.cols());
            probe.R.row(0) = physics_collocation_path_.row(i);
            calculatePotentialDispatched(probe);
            if (probe.E.size() == 0 || !std::isfinite(probe.E(0, 0)))
                return true;  // no usable profile: do not filter
            profile(i) = probe.E(0, 0);
            gpr::Observation variance_probe;
            variance_probe.R.resize(1, physics_collocation_path_.cols());
            variance_probe.R.row(0) = physics_collocation_path_.row(i);
            calculateVarianceDispatched(variance_probe);
            const double energy_variance =
                variance_probe.E.size() > 0 ? variance_probe.E(0, 0) : 0.0;
            sigma(i) = std::isfinite(energy_variance) && energy_variance > 0.0
                           ? std::sqrt(energy_variance)
                           : 0.0;
        }
        const double range = profile.maxCoeff() - profile.minCoeff();
        if (!(range > 0.0)) return true;
        double total_variation = 0.0;
        double sigma_tv = 0.0;
        for (Eigen::Index i = 1; i < m; ++i) {
            total_variation += std::abs(profile(i) - profile(i - 1));
            sigma_tv += sigma(i) + sigma(i - 1);
        }
        constexpr int kMaxBarriers = 2;
        const double bound = 2.0 * kMaxBarriers * range;
        return total_variation - bound <= sigma_tv;
    };

    constexpr int kPhysicsCheckedCandidates = 3;
    const GridCandidate* selected = nullptr;
    const int check_count = std::min<int>(kPhysicsCheckedCandidates,
                                          static_cast<int>(candidates.size()));
    for (int c = 0; c < check_count; ++c) {
        if (bandProfileAccepted(candidates[static_cast<std::size_t>(c)])) {
            selected = &candidates[static_cast<std::size_t>(c)];
            break;
        }
        if (stopForWallClock()) return;
    }
    if (selected == nullptr) selected = &candidates.front();

    fillLengthscales(selected->s);
    sexpat_cov_func->setMagnSigma2(selected->prefactor);
    const double fitted_physical =
        trainingToPhysicalNoiseVariance(selected->noise);
    if (synchronizeEffectiveLikelihoodNoise(fitted_physical, nullptr) ==
        LikelihoodNoiseVarianceUpdate::Invalid) {
        lik_gaussian->setSigma2(selected->noise);
        sigma2 = fitted_physical;
        last_effective_training_sigma2_ = selected->noise;
    }
    if (this->report_level >= 2) {
        log_man << "Chem-factorized optimization: s=" << selected->s
                << " noise=" << selected->noise
                << " prefactor=" << selected->prefactor
                << " NLML=" << selected->nlml << " (rank "
                << (selected - candidates.data()) << " after physics filter)"
                << "\n";
    }
    if (stopForWallClock()) return;
    // The grid is not an rgmin fit. A previous budget must not stay attached
    // to the scale this search adopted.
    failedOptimizer = false;
    last_scg_exhausted_iteration_budget_ = false;
    last_fit_iterations_ = 0;
    last_fit_restarts_ = 0;
    last_fit_stop_reason_ = "library";
    updateModelWithFullData(observation);
}

void GaussianProcessRegression::setRequireScgFallbackImprovement(
    bool enabled) noexcept
{
    optimizer_state_->require_scg_fallback_improvement = enabled;
}

bool GaussianProcessRegression::requiresScgFallbackImprovement() const noexcept
{
    return optimizer_state_->require_scg_fallback_improvement;
}

std::size_t GaussianProcessRegression::nonfiniteMarginalLikelihoodRejections()
    const noexcept
{
    return optimizer_state_->nonfinite_marginal_likelihood_rejections;
}

}  // namespace gpr
