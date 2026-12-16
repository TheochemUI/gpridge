// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "../GaussianProcessRegression.h"

#ifdef GPR_LINALG_KOKKOS
#include <cstring>
#include <exception>
#include <iostream>
#include <vector>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../linalg/ExactSchur.h"
#include "../../linalg/KokkosMolecularPosterior.h"
#include "../../linalg/TeamFactor.h"

namespace gpr {

namespace {
/// Add what one device operation moved across the host boundary.
void accountDeviceTransfers(const linalg::KokkosMolecularStats& before,
                            const linalg::KokkosMolecularStats& after)
{
    DeviceResidency::input_bytes += after.input_bytes - before.input_bytes;
    DeviceResidency::output_bytes += after.output_bytes - before.output_bytes;
}
}  // namespace

bool GaussianProcessRegression::canUseDevicePosterior() const
{
    if (!sexpat_cov_func || !const_cov_fun || !lik_gaussian ||
        atomic_environment_model_ || use_hssvd_backend_ || use_correction_ ||
        use_rigid_null_deflation_ || sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel() ||
        hyperparameter_objective_mode_ != HyperparameterObjectiveMode::NLML)
        return false;
    const auto& lengths = sexpat_cov_func->getLengthScaleRef();
    if (lengths.size() != sexpat_cov_func->getConfInfo().n_pt) return false;
    const double magnitude = sexpat_cov_func->getMagnSigma2();
    const double constant = const_cov_fun->getConstSigma2();
    if (!std::isfinite(magnitude) || !(magnitude > 0.0) ||
        !std::isfinite(constant) || constant < 0.0 ||
        !std::isfinite(jitter_sigma2) || jitter_sigma2 < 0.0 ||
        !lengths.allFinite() || !(lengths.array() > 0.0).all())
        return false;
    return true;
}

bool GaussianProcessRegression::hasDevicePosterior() const noexcept
{
    return device_posterior_ && device_posterior_->valid();
}

std::optional<double> GaussianProcessRegression::conditionDevicePosterior(
    const EigenMatrix& x, const Eigen::VectorXd& indices,
    const Eigen::VectorXd& targets, bool placeholder_targets)
{
    if (!canUseDevicePosterior() || x.rows() == 0 ||
        x.rows() >= device_row_limit_) {
        if (x.rows() != 0) {
            ++DeviceResidency::host_fallbacks;
            // The same properties canUseDevicePosterior tests, one count each.
            using R = DeviceResidency;
            const auto count = [](bool unsupported, R::Reason reason) {
                if (unsupported) ++R::fallback_reasons[reason];
            };
            count(!sexpat_cov_func, R::NoPairKernel);
            count(!const_cov_fun, R::NoConstantKernel);
            count(!lik_gaussian, R::NonGaussianLikelihood);
            count(static_cast<bool>(atomic_environment_model_),
                  R::EnvironmentModel);
            count(use_hssvd_backend_, R::StableBasis);
            count(use_correction_, R::ResidualCorrection);
            count(use_rigid_null_deflation_, R::RigidNullDeflation);
            count(sexpat_cov_func && sexpat_cov_func->usesManifoldChart(),
                  R::ManifoldChart);
            count(sexpat_cov_func && sexpat_cov_func->usesGeodesicHeatKernel(),
                  R::GeodesicHeatKernel);
            count(hyperparameter_objective_mode_ !=
                      HyperparameterObjectiveMode::NLML,
                  R::ObjectiveNotNlml);
            count(sexpat_cov_func &&
                      sexpat_cov_func->getLengthScaleRef().size() !=
                          sexpat_cov_func->getConfInfo().n_pt,
                  R::LengthScalesNotPerPairType);
            count(x.rows() >= device_row_limit_, R::DeviceMemory);
            const bool bad_inputs =
                (sexpat_cov_func &&
                 (!std::isfinite(sexpat_cov_func->getMagnSigma2()) ||
                  !(sexpat_cov_func->getMagnSigma2() > 0.0) ||
                  !sexpat_cov_func->getLengthScaleRef().allFinite() ||
                  !(sexpat_cov_func->getLengthScaleRef().array() > 0.0)
                       .all())) ||
                (const_cov_fun &&
                 (!std::isfinite(const_cov_fun->getConstSigma2()) ||
                  const_cov_fun->getConstSigma2() < 0.0)) ||
                !std::isfinite(jitter_sigma2) || jitter_sigma2 < 0.0;
            count(bad_inputs, R::InvalidConditioningInputs);
        }
        device_posterior_.reset();
        return std::nullopt;
    }
    const auto& configuration = sexpat_cov_func->getConfInfo();
    const double far = sexpat_cov_func->farFieldRadius();
    rigid_deflation_.reset();
    rigid_deflation_diag_ = RigidDeflationDiagnostic{};
    rigid_deflation_diag_.requested = use_rigid_null_deflation_;
    rigid_deflation_diag_.full_rows = x.rows();
    rigid_deflation_diag_.deflated_rows = x.rows();
    rigid_deflation_diag_.reason = "disabled_by_config";
    if (!device_posterior_ || device_posterior_.use_count() > 1 ||
        !device_posterior_->matchesConfiguration(configuration, far))
        device_posterior_ = std::make_shared<linalg::KokkosMolecularPosterior>(
            configuration, far);
    prepareTrainingPermutation(indices);
    const EigenMatrix ordered = rowsInTrainingFactorLayout(x);
    const Eigen::VectorXd ordered_indices = permuteTrainingVector(indices);
    const Eigen::VectorXd noise =
        lik_gaussian->evaluateTrainingVariance(ordered);
    const auto& length_matrix = sexpat_cov_func->getLengthScaleRef();
    const Eigen::VectorXd lengths = Eigen::Map<const Eigen::VectorXd>(
        length_matrix.data(), length_matrix.size());
    double result = std::numeric_limits<double>::infinity();
    bool factor_changed = false;
    const auto condition = [&](double jitter) {
        const auto started = std::chrono::steady_clock::now();
        const double factor_before = linalg::teamFactorWallSeconds();
        const double solve_before = linalg::teamSolveWallSeconds();
        const auto before = device_posterior_->stats();
        const double value = device_posterior_->condition(
            ordered, ordered_indices, permuteTrainingVector(targets), noise,
            lengths, sexpat_cov_func->getMagnSigma2(),
            const_cov_fun->getConstSigma2(), kernelNuggetCoefficient(x.rows()),
            jitter, require_factor_append_);
        const double factor = linalg::teamFactorWallSeconds() - factor_before;
        const double solve = linalg::teamSolveWallSeconds() - solve_before;
        const double wall = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - started)
                                .count();
        PhaseTimers::assembly_seconds += std::max(0.0, wall - factor - solve);
        PhaseTimers::cholesky_seconds += factor;
        PhaseTimers::posterior_seconds += solve;
        const auto after = device_posterior_->stats();
        ++DeviceResidency::conditions;
        DeviceResidency::factorizations +=
            after.factorizations - before.factorizations;
        DeviceResidency::appends += after.appends - before.appends;
        DeviceResidency::reuses += after.reuses - before.reuses;
        accountDeviceTransfers(before, after);
        full_cholesky_factorizations_for_testing_ +=
            after.factorizations - before.factorizations;
        incremental_cholesky_updates_for_testing_ +=
            after.appends - before.appends;
        serial_factor_reuses_for_testing_ += after.reuses - before.reuses;
        factor_changed = factor_changed ||
                         after.factorizations != before.factorizations ||
                         after.appends != before.appends;
        return value;
    };
    // The posterior replaces the factor this handle holds; dropped first, the
    // old factor's device memory is free for the new one.
    resident_training_factor_.reset();
    try {
        result = condition(jitter_sigma2);
        double rescue = std::max(jitter_sigma2, 1e-10);
        for (int attempt = 0;
             !require_factor_append_ && !std::isfinite(result) && attempt < 5;
             ++attempt) {
            result = condition(jitter_sigma2 + rescue);
            rescue *= 10.0;
        }
    } catch (const std::exception& error) {
        if (!linalg::isDeviceAllocationFailure(error)) throw;
        // The device cannot hold a factor of this order: the posterior is
        // released and this design and every larger one are conditioned on
        // the host.
        std::cerr << "gpr: " << error.what() << " Conditioning " << x.rows()
                  << " training rows and more on the host.\n";
        device_posterior_.reset();
        device_row_limit_ = std::min(device_row_limit_, x.rows());
        ++DeviceResidency::host_fallbacks;
        ++DeviceResidency::fallback_reasons[DeviceResidency::DeviceMemory];
        return std::nullopt;
    }
    device_targets_placeholder_ = placeholder_targets;
    is_decomposed_succesfully = std::isfinite(result);
    is_training_cov_matrix_evaluated = is_decomposed_succesfully;
    resident_training_factor_ = device_posterior_->factorHandle();
    L.resize(0, 0);
    C.resize(0, 0);
    a.resize(0);
    b.resize(0);
    dense_results_.clear();
    if (factor_changed) training_inverse_diagonal_.resize(0);
    serial_factor_signature_.valid = false;
    serial_factor_signature_.predictive = false;
    hssvd_basis_valid_ = false;
    descriptor_predictor_ready_ = false;
    hssvd_variance_calibration_factor_ = 1.0;
    return result;
}

bool GaussianProcessRegression::devicePosteriorGradient(
    Eigen::VectorXd& gradient)
{
    if (!hasDevicePosterior()) return false;
    const auto before = device_posterior_->stats();
    const double noise =
        theta_includes_likelihood_noise_ ? likelihoodNoiseVariance() : 0.0;
    const double data_scale = hyperparameterDataTermScale();
    // Inside a tied objective the members of a tie group hold one length,
    // and the optimizer reads only the sum of their derivatives. The device
    // then contracts each group once. A group splits into its active and its
    // held members: the active sum goes to the first active member, where
    // the mask below keeps it and the tie reduction adds it to the leader;
    // the held sum is dropped, as the mask would drop its entries. Any other
    // caller, and a point where the lengths of a group differ, gets one
    // derivative per pair type.
    std::vector<int> type_group, group_slot;
    const auto& length_matrix = sexpat_cov_func->getLengthScaleRef();
    const Eigen::Index types = length_matrix.size();
    if (tied_length_scale_gradient_ && lengthScaleTiesActive(types)) {
        const auto& ties = length_scale_ties_;
        const auto& active = scg_opt_settings.active_parameters;
        const double* length = length_matrix.data();
        const std::size_t count = static_cast<std::size_t>(types);
        std::vector<int> active_group(count, -1), held_group(count, -1);
        type_group.resize(count);
        bool tied = true;
        for (std::size_t t = 0; t < count; ++t) {
            const auto leader = static_cast<std::size_t>(ties.leader[t]);
            if (leader >= count ||
                std::memcmp(&length[t], &length[leader], sizeof(double)) != 0) {
                tied = false;
                break;
            }
            const bool is_active = t + 1 >= active.size() || active[t + 1];
            int& group = (is_active ? active_group : held_group)[leader];
            if (group < 0) {
                group = static_cast<int>(group_slot.size());
                group_slot.push_back(is_active ? static_cast<int>(t) : -1);
            }
            type_group[t] = group;
        }
        if (!tied) {
            type_group.clear();
            group_slot.clear();
        }
    }
    gradient = type_group.empty()
                   ? device_posterior_->gradient(noise, data_scale)
                   : device_posterior_->gradient(noise, type_group, group_slot,
                                                 data_scale);
    ++DeviceResidency::gradients;
    accountDeviceTransfers(before, device_posterior_->stats());
    const FieldMatrixd prior = sexpat_cov_func->calculateLogPriorGradient();
    if (prior.size() > gradient.size())
        throw std::logic_error("kernel prior exceeds device parameter count");
    if (!unregularized_marginal_likelihood_ && prior.size())
        gradient.head(prior.size()) -=
            Eigen::Map<const Eigen::VectorXd>(prior.data(), prior.size());
    const auto& active = scg_opt_settings.active_parameters;
    const std::size_t held = std::min<std::size_t>(
        active.size(), static_cast<std::size_t>(gradient.size()));
    for (std::size_t i = 0; i < held; ++i)
        if (!active[i]) gradient(static_cast<Eigen::Index>(i)) = 0.0;
    return true;
}

bool GaussianProcessRegression::predictDevicePosterior(Observation& image,
                                                       bool variance)
{
    if (!hasDevicePosterior()) return false;
    EigenMatrix rows;
    Eigen::VectorXd indices, result;
    aux::AuxiliaryFunctionality auxiliary;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(image.R, rows, indices);
    const auto before = device_posterior_->stats();
    device_posterior_->predict(
        rows, indices, variance ? nullptr : &result,
        variance ? &result : nullptr,
        variance && linalg::stablePosteriorVarianceEnabled());
    ++DeviceResidency::predictions;
    accountDeviceTransfers(before, device_posterior_->stats());
    if (variance) {
        priorFromKernelDiagonal(rows, result);
        result *= hssvd_variance_calibration_factor_;
    }
    const Eigen::Index n = image.R.rows(), d = image.R.cols();
    image.E = Eigen::Map<const Eigen::RowVectorXd>(result.data(), n);
    image.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                             Eigen::Dynamic, Eigen::ColMajor>>(
        result.data() + n, n, d);
    if (!variance) ++num_of_potential_calls;
    return true;
}

void GaussianProcessRegression::refreshDeviceVarianceCalibration()
{
    hssvd_variance_calibration_factor_ = 1.0;
    const Eigen::VectorXd alpha = device_posterior_->downloadAlpha();
    if (alpha.size() < 2) return;
    if (looCalibrationIsUnityFromCholeskyDiagonal(
            alpha, device_posterior_->downloadFactorDiagonal()))
        return;
    const Eigen::VectorXd& inverse_diagonal =
        trainingInverseDiagonalInFactorLayout();
    if (inverse_diagonal.size() == alpha.size())
        hssvd_variance_calibration_factor_ =
            looVarianceCalibrationFactor(alpha, inverse_diagonal);
}

void GaussianProcessRegression::materializeDeviceFactor() const
{
    if (hasDevicePosterior() && L.rows() != device_posterior_->order()) {
        const auto before = device_posterior_->stats();
        L = device_posterior_->downloadFactor();
        ++DeviceResidency::factor_downloads;
        DeviceResidency::factor_download_bytes +=
            static_cast<std::size_t>(L.size()) * sizeof(double);
        accountDeviceTransfers(before, device_posterior_->stats());
    }
}
void GaussianProcessRegression::materializeDeviceAlpha() const
{
    if (hasDevicePosterior() && a.size() != device_posterior_->order()) {
        const auto before = device_posterior_->stats();
        a = device_posterior_->downloadAlpha();
        ++DeviceResidency::coefficient_downloads;
        DeviceResidency::coefficient_download_bytes +=
            static_cast<std::size_t>(a.size()) * sizeof(double);
        accountDeviceTransfers(before, device_posterior_->stats());
    }
}

}  // namespace gpr
#else
namespace gpr {

bool GaussianProcessRegression::canUseDevicePosterior() const
{
    return false;
}
bool GaussianProcessRegression::hasDevicePosterior() const noexcept
{
    return false;
}
std::optional<double> GaussianProcessRegression::conditionDevicePosterior(
    const EigenMatrix&, const Eigen::VectorXd&, const Eigen::VectorXd&, bool)
{
    return std::nullopt;
}
bool GaussianProcessRegression::devicePosteriorGradient(Eigen::VectorXd&)
{
    return false;
}
bool GaussianProcessRegression::predictDevicePosterior(Observation&, bool)
{
    return false;
}
void GaussianProcessRegression::refreshDeviceVarianceCalibration() { }
void GaussianProcessRegression::materializeDeviceFactor() const { }
void GaussianProcessRegression::materializeDeviceAlpha() const { }

}  // namespace gpr
#endif
