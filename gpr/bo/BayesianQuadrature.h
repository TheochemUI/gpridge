// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_BAYESIAN_QUADRATURE_H_
#define GPR_BO_BAYESIAN_QUADRATURE_H_

#include <Eigen/Dense>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace gpr::bo {

/// Hyperparameter inference could not produce a posterior: the optimizer
/// failed, or the length-scale marginalization had no finite density or
/// curvature. The model keeps its previous state. The library does not fall
/// back to a different hyperparameter treatment, so a caller that wants one
/// asks for it with a different `BayesianQuadratureHyperMode`.
class BayesianQuadratureInferenceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// A posterior could not be built at one hyperparameter vector: the
/// covariance did not factor, or a leave-one-out precision was not positive,
/// or a posterior integral covariance lost its definiteness to roundoff. The
/// C API reports it as GPR_ERR_CHOLESKY. The hyperparameter optimizer scores
/// such a trial point as infinite and counts it in
/// `BayesianQuadratureFitReport::failed_trials`; it throws a plain
/// `BayesianQuadratureInferenceError` when every trial point failed.
class BayesianQuadratureNumericalError
    : public BayesianQuadratureInferenceError {
public:
    using BayesianQuadratureInferenceError::BayesianQuadratureInferenceError;
};

/// The covariance matrix did not factor: it is singular or not positive
/// definite at the stored hyperparameters. The C API reports it as
/// GPR_ERR_CHOLESKY like any other BayesianQuadratureNumericalError, and the
/// hyperparameter optimizer counts it as a failed trial.
class BayesianQuadratureCholeskyError
    : public BayesianQuadratureNumericalError {
public:
    using BayesianQuadratureNumericalError::BayesianQuadratureNumericalError;
};

enum class BayesianQuadratureKernel {
    SquaredExponential,
    Matern32Product,
    Matern52Product,
    Matern32Isotropic,
    Matern52Isotropic,
};

enum class BayesianQuadratureHyperMode {
    Fixed,
    MarginalLikelihood,
    Map,
    TpMarginal,
    Marginalized,
};

/// Basis of the flat-prior Bayes–Sard mean model. It sets the posterior mean
/// and variance, the integral moments, the acquisition scores, the
/// leave-one-out calibration, and the amplitude profile and evidence of the
/// hyperparameter fit. `FollowConfig` keeps the v1 switch `use_prior_mean`:
/// true is the constant basis, false is none.
enum class BayesianQuadratureBasis {
    FollowConfig = -1,
    None = 0,
    Constant = 1,
    Affine = 2,
};

enum class BayesianQuadratureMeasureKind {
    LebesgueBox,
    UniformBox,
    Gaussian,
};

struct BayesianQuadratureMeasure {
    BayesianQuadratureMeasureKind kind =
        BayesianQuadratureMeasureKind::LebesgueBox;
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    Eigen::VectorXd mean;
    Eigen::MatrixXd covariance;
};

struct BayesianQuadratureConfig {
    int dimension = 1;
    BayesianQuadratureKernel kernel =
        BayesianQuadratureKernel::SquaredExponential;
    bool ard = false;
    BayesianQuadratureHyperMode hyper_mode =
        BayesianQuadratureHyperMode::Marginalized;
    double magn_sigma2 = 0.0;
    double lengthscale = 0.0;
    double extra_sigma2 = 0.0;
    bool optimize_extra_sigma2 = false;
    double jitter_sigma2 = 1e-12;
    double kappa_max = 0.0;
    bool use_prior_mean = true;
    double ls_prior_mu = 0.0;
    double ls_prior_s2 = 1.0;
    double ls_prior_nu = 4.0;
    double tp_hyperprior_a = 2.0;
    double tp_hyperprior_b = 0.0;
    int quad_nodes = 0;
    int gl_max_panels = 0;
    int max_iter = 200;
    double tol_func = 1e-6;
    double tol_sol = 1e-6;
    int report_level = 0;
    bool interpolate_candidate_noise = false;
    BayesianQuadratureBasis basis = BayesianQuadratureBasis::FollowConfig;
};

struct BayesianQuadratureIntegral {
    double mean = 0.0;
    double variance = 0.0;
};

struct BayesianQuadratureCumulative {
    Eigen::VectorXd mean;
    Eigen::MatrixXd covariance;
};

struct BayesianQuadratureIntegralReport {
    double mean = 0.0;
    double variance = 0.0;
    double std_dev = 0.0;
    double prior_integral_variance = 0.0;
    double explained_variance = 0.0;
    double mean_shift_variance = 0.0;
    double aleatoric_variance = 0.0;
    double epistemic_variance = 0.0;
    double hyperparameter_variance = 0.0;
    double loo_calibration_scale = 1.0;
    double tp_variance_scale = 1.0;
    double condition_number = 0.0;
    double effective_nugget = 0.0;
    int quadrature_models = 0;
    /// Conditional integral variance with observation noise removed and
    /// without the leave-one-out factor. LOO is not a coverage guarantee.
    double gp_variance = 0.0;
    /// Observation-noise contribution already inside `variance`.
    double observation_noise_variance = 0.0;
    /// Bound on the kernel-moment and roundoff error. It is not added into
    /// `variance`.
    double numerical_abs_tolerance = 0.0;
    /// Root-mean-square leave-one-out residual. This may be below one.
    /// `loo_calibration_scale` is the v1 factor, which is at least one, and
    /// it is a diagnostic rather than a coverage correction.
    double loo_predictive_scale = 1.0;
    /// Total variance without the leave-one-out factor.
    double variance_model = 0.0;
    double measure_mass = 0.0;
};

struct BayesianQuadratureCalibration {
    double nominal_probability = 0.0;
    double empirical_coverage = 0.0;
    double calibrated_coverage = 0.0;
    double calibration_scale = 1.0;
    double mean_standardized_residual = 0.0;
    double rms_standardized_residual = 0.0;
    double mean_log_predictive_density = 0.0;
    std::vector<double> z_scores;
};

struct BayesianQuadratureFitReport {
    double objective = 0.0;
    double log_determinant = 0.0;
    double quadratic = 0.0;
    double signal_variance = 0.0;
    double noise_variance = 0.0;
    int optimizer_iterations = 0;
    /// Trial points of the last hyperparameter optimization whose posterior
    /// could not be built (see BayesianQuadratureNumericalError).
    int failed_trials = 0;
};

struct BayesianQuadratureSelection {
    std::vector<int> indices;
    Eigen::VectorXd reductions;
};

class BayesianQuadratureModel;

namespace testing {
/// Test-only fault injection: `fault(trial)` returns true to make the
/// `trial`-th (0-based) objective evaluation of a hyperparameter optimization
/// fail with a BayesianQuadratureNumericalError. The hook is per thread; an
/// empty function removes it.
using HyperparameterTrialFault = std::function<bool(int trial)>;
void setHyperparameterTrialFault(HyperparameterTrialFault fault);

/// One quadrature model of the joint posterior of cumulative integrals.
/// With `degrees` > 0 it is a multivariate Student-t with that many degrees
/// of freedom and scale matrix `scale`; with `degrees` == 0 it is Gaussian
/// with covariance `scale`.
struct CumulativeComponent {
    double weight = 0.0;
    double degrees = 0.0;
    Eigen::VectorXd mean;
    Eigen::MatrixXd scale;
};

/// Test-only view of the mixture that sampleCumulative draws from.
std::vector<CumulativeComponent> cumulativeComponents(
    const BayesianQuadratureModel& model,
    const Eigen::Ref<const Eigen::VectorXd>& lower,
    const Eigen::Ref<const Eigen::MatrixXd>& uppers);
}  // namespace testing

class BayesianQuadratureModel {
public:
    explicit BayesianQuadratureModel(
        const BayesianQuadratureConfig& config = {});
    ~BayesianQuadratureModel();
    BayesianQuadratureModel(BayesianQuadratureModel&&) noexcept;
    BayesianQuadratureModel& operator=(BayesianQuadratureModel&&) noexcept;
    BayesianQuadratureModel(const BayesianQuadratureModel&) = delete;
    BayesianQuadratureModel& operator=(const BayesianQuadratureModel&) = delete;

    void reset(const BayesianQuadratureConfig& config = {});
    [[nodiscard]] int dimension() const noexcept;
    [[nodiscard]] int observationCount() const noexcept;
    [[nodiscard]] int lengthscaleCount() const noexcept;
    [[nodiscard]] bool trained() const noexcept;

    /**
     * @brief Train and infer the integration box from the training extrema.
     *
     * Length-scale fitting uses the span and the gaps of the stored
     * coordinates. This clears any box stored by the bounded overload, so a
     * later refit matches a model that was never given bounds.
     */
    void train(const Eigen::Ref<const Eigen::MatrixXd>& points,
               const Eigen::Ref<const Eigen::VectorXd>& values,
               const Eigen::Ref<const Eigen::VectorXd>& noise_variances);
    /**
     * @brief Train and store an explicit integration box.
     *
     * Hyperparameter fitting uses `upper - lower` as the domain width and
     * includes those endpoints when it measures gaps. Every component must
     * be finite, `lower[d] < upper[d]`, and every training coordinate must
     * satisfy `lower[d] <= x[i, d] <= upper[d]`. The box is kept for later
     * refits and for appended rows, which must lie inside it.
     */
    void train(const Eigen::Ref<const Eigen::MatrixXd>& points,
               const Eigen::Ref<const Eigen::VectorXd>& values,
               const Eigen::Ref<const Eigen::VectorXd>& noise_variances,
               const Eigen::Ref<const Eigen::VectorXd>& lower,
               const Eigen::Ref<const Eigen::VectorXd>& upper);
    void append(const Eigen::Ref<const Eigen::MatrixXd>& points,
                const Eigen::Ref<const Eigen::VectorXd>& values,
                const Eigen::Ref<const Eigen::VectorXd>& noise_variances,
                bool refit);
    BayesianQuadratureFitReport fitHyperparameters(
        BayesianQuadratureHyperMode mode);

    [[nodiscard]] Eigen::VectorXd lengthscales() const;
    void setLengthscales(const Eigen::Ref<const Eigen::VectorXd>& values);
    [[nodiscard]] double signalVariance() const;
    void setSignalVariance(double value);
    [[nodiscard]] double extraNoiseVariance() const;
    void setExtraNoiseVariance(double value);
    [[nodiscard]] BayesianQuadratureBasis basis() const;
    void setBasis(BayesianQuadratureBasis basis);

    void predict(const Eigen::Ref<const Eigen::MatrixXd>& queries,
                 Eigen::VectorXd& mean, Eigen::VectorXd* variance) const;
    [[nodiscard]] Eigen::VectorXd kernelMean(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::VectorXd>& upper,
        const Eigen::MatrixXd* points = nullptr) const;
    [[nodiscard]] double kernelDoubleIntegral(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::VectorXd>& upper) const;

    [[nodiscard]] BayesianQuadratureIntegral integrate(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::VectorXd>& upper) const;
    [[nodiscard]] BayesianQuadratureIntegralReport integrateReport(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::VectorXd>& upper) const;
    /**
     * @brief Integrate under an explicit measure.
     *
     * A Lebesgue box is the historical `integrate(lower, upper)` call.
     * A uniform box divides that integral by the volume, so the result is an
     * expectation and a constant function integrates to itself. A Gaussian
     * measure uses the closed squared-exponential formula, or the same
     * gamma mixture for an isotropic Matérn. A product Matérn needs a
     * diagonal covariance because each axis has its own mixture.
     */
    [[nodiscard]] BayesianQuadratureIntegralReport integrateReport(
        const BayesianQuadratureMeasure& measure) const;
    [[nodiscard]] BayesianQuadratureCumulative integrateCumulative(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::MatrixXd>& uppers) const;
    /**
     * @brief Seeded draws from the joint posterior of the cumulative
     * integrals, one row per draw.
     *
     * Each draw picks a quadrature model with its posterior weight and then
     * samples that model: a multivariate Student-t with one chi-squared
     * scale shared by the row when the amplitude is marginalized, otherwise
     * a Gaussian with the leave-one-out factor. The draws have the mean and
     * covariance of integrateCumulative when every Student-t model has at
     * least three degrees of freedom; below that the reported covariance
     * uses the bounded factor nu / max(1, nu - 2) and the draws keep the
     * Student-t tails.
     */
    [[nodiscard]] Eigen::MatrixXd sampleCumulative(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::MatrixXd>& uppers, int draws,
        std::uint64_t seed) const;

    [[nodiscard]] Eigen::VectorXd candidateVarianceReduction(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::VectorXd>& upper,
        const Eigen::Ref<const Eigen::MatrixXd>& candidates,
        const Eigen::VectorXd* candidate_noise) const;
    [[nodiscard]] BayesianQuadratureSelection selectBatchCandidates(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::VectorXd>& upper,
        const Eigen::Ref<const Eigen::MatrixXd>& candidates,
        const Eigen::VectorXd* candidate_noise, int batch_size) const;
    [[nodiscard]] BayesianQuadratureCalibration calibrateLoo(
        double nominal_probability) const;

private:
    friend std::vector<testing::CumulativeComponent>
    testing::cumulativeComponents(
        const BayesianQuadratureModel& model,
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::MatrixXd>& uppers);

    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpr::bo

#endif  // GPR_BO_BAYESIAN_QUADRATURE_H_
