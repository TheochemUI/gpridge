// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_BAYESIAN_QUADRATURE_H_
#define GPR_BO_BAYESIAN_QUADRATURE_H_

#include <Eigen/Dense>
#include <cstdint>
#include <memory>
#include <vector>

namespace gpr::bo {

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
};

struct BayesianQuadratureSelection {
    std::vector<int> indices;
    Eigen::VectorXd reductions;
};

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
    [[nodiscard]] BayesianQuadratureCumulative integrateCumulative(
        const Eigen::Ref<const Eigen::VectorXd>& lower,
        const Eigen::Ref<const Eigen::MatrixXd>& uppers) const;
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
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpr::bo

#endif  // GPR_BO_BAYESIAN_QUADRATURE_H_
