// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Prior algebra, two-level Kennedy-O'Hagan autoregressive co-kriging, and
// expert/committee GP posterior merges (PoE, gPoE, BCM, rBCM).
//
// Physics residual means route through canonical rgpot and PotentialWrapper
// surfaces. Hyperparameter and expert-weight optimization route through rgmin.
// Band-to-dimer carryover supports both direct model attachment and committee
// posterior combination.

#ifndef GPR_PRIOR_ALGEBRA_H_
#define GPR_PRIOR_ALGEBRA_H_

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../covariance_functions/KernelAlgebra.h"
#include "../ml/GaussianProcessRegression.h"
#include "SurfacePriorMean.h"

namespace atmd {
class AtomicDimer;
}

namespace gpr {

struct RgpotLjTag { };
struct RgpotEamAlTag { };
inline constexpr RgpotLjTag rgpot_lj{};
inline constexpr RgpotEamAlTag rgpot_eam_al{};

enum class ExpertMergeRule {
    PoE = 0,
    GPoE = 1,
    BCM = 2,
    RBCM = 3,
};

struct GaussianExpert {
    double mean = 0.0;
    double variance = 1.0;
};

struct ExpertPrediction {
    double mean = 0.0;
    double variance = 1.0;
};

[[nodiscard]] ExpertPrediction productOfExperts(
    const std::vector<GaussianExpert>& experts);

[[nodiscard]] ExpertPrediction generalizedProductOfExperts(
    const std::vector<GaussianExpert>& experts,
    const std::vector<double>& beta);

[[nodiscard]] ExpertPrediction bayesianCommitteeMachine(
    const std::vector<GaussianExpert>& experts, GaussianExpert prior);

/// Deisenroth & Ng (2015) robust Bayesian committee machine. Empty beta uses
/// differential-entropy weights beta_m = max(0, 0.5 * log(var_0 / var_m)).
[[nodiscard]] ExpertPrediction robustBayesianCommitteeMachine(
    const std::vector<GaussianExpert>& experts, GaussianExpert prior,
    const std::vector<double>& beta = {});

[[nodiscard]] std::vector<double> differentialEntropyWeights(
    const std::vector<GaussianExpert>& experts, double prior_variance,
    bool normalize = false);

/// Learn simplex expert weights (beta_m >= 0, sum_m beta_m = 1) minimizing
/// negative log predictive density on calibration targets via rgmin L-BFGS.
[[nodiscard]] Eigen::VectorXd learnExpertWeights(
    const Eigen::VectorXd& targets, const Eigen::MatrixXd& expert_means,
    const Eigen::MatrixXd& expert_variances, std::size_t max_iterations = 100);

enum class KohKernelFamily {
    SquaredExponential = 0,
    Matern52 = 1,
};

struct KennedyOHaganConfig {
    KohKernelFamily low_kernel = KohKernelFamily::SquaredExponential;
    KohKernelFamily discrepancy_kernel = KohKernelFamily::SquaredExponential;
    bool ard = false;
    bool learn_rho = true;
    bool learn_noise = false;
    /// Add Gaussian priors on the log variances and log length scales of both
    /// kernels, centred on their initial values. rho and the noise variances
    /// stay unregularized; only the box bounds limit them.
    bool map_regularization = true;
    double rho = 1.0;
    double low_variance = 1.0;
    double discrepancy_variance = 1.0;
    double low_noise_variance = 1e-8;
    double high_noise_variance = 1e-8;
    /// Box bound on |rho| during hyperparameter optimization.
    double max_abs_rho = 25.0;
    /// Half-width in log-lengthscale coordinates around the data spread anchor.
    double log_lengthscale_half_width = 6.0;
    /// Variance of the weakly-informative log-Gaussian lengthscale hyperprior.
    double log_lengthscale_prior_variance = 4.0;
    /// Variance of the weakly-informative log-Gaussian amplitude hyperprior.
    double log_amplitude_prior_variance = 16.0;
    std::size_t max_iterations = 120;
    double gradient_tolerance = 1e-6;
};

/// Two-level autoregressive co-kriging GP: f_high(x) = rho * f_low(x) +
/// delta(x). Supports scalar energy or joint [E; G] observations, sampled
/// low+high levels or a deterministic SurfacePriorMean (canonical rgpot) cheap
/// level, and analytic-gradient NLML / MAP hyperparameter learning through
/// rgmin. Each fidelity block of the covariance carries a diagonal floor of
/// 1e-10 times the mean diagonal of its noise-free part. The floor is a
/// smooth function of the hyperparameters, applied in fit, prediction and the
/// NLML, whose gradient includes its derivative.
class KennedyOHaganModel {
public:
    explicit KennedyOHaganModel(KennedyOHaganConfig config = {});

    void setScalarData(const Eigen::MatrixXd& x_low,
                       const Eigen::VectorXd& e_low,
                       const Eigen::MatrixXd& x_high,
                       const Eigen::VectorXd& e_high);

    void setData(const Eigen::MatrixXd& x_low, const Eigen::VectorXd& e_low,
                 const Eigen::MatrixXd& g_low, const Eigen::MatrixXd& x_high,
                 const Eigen::VectorXd& e_high, const Eigen::MatrixXd& g_high);

    void setSurfaceScalarData(
        std::shared_ptr<const priors::SurfacePriorMean> low_surface,
        const Eigen::MatrixXd& x_high, const Eigen::VectorXd& e_high);

    void setSurfaceData(
        std::shared_ptr<const priors::SurfacePriorMean> low_surface,
        const Eigen::MatrixXd& x_high, const Eigen::VectorXd& e_high,
        const Eigen::MatrixXd& g_high);

    [[nodiscard]] Eigen::VectorXd packParameters() const;
    void unpackParameters(const Eigen::VectorXd& theta);

    [[nodiscard]] double negativeLogMarginalLikelihood(
        const Eigen::VectorXd& theta, Eigen::VectorXd* gradient) const;

    [[nodiscard]] bool fit();
    [[nodiscard]] bool optimizeHyperparameters();

    void predictScalar(const Eigen::MatrixXd& queries,
                       Eigen::VectorXd& energy_mean,
                       Eigen::VectorXd& energy_variance) const;

    void predict(const Eigen::MatrixXd& queries, Eigen::VectorXd& energy_mean,
                 Eigen::VectorXd& energy_variance,
                 Eigen::MatrixXd& gradient_mean,
                 Eigen::MatrixXd& gradient_variance) const;

    [[nodiscard]] bool fitted() const noexcept
    {
        return fitted_;
    }
    [[nodiscard]] double rho() const noexcept
    {
        return rho_;
    }
    [[nodiscard]] double lowVariance() const noexcept
    {
        return low_variance_;
    }
    [[nodiscard]] double discrepancyVariance() const noexcept
    {
        return discrepancy_variance_;
    }
    [[nodiscard]] double lowNoiseVariance() const noexcept
    {
        return low_noise_variance_;
    }
    [[nodiscard]] double highNoiseVariance() const noexcept
    {
        return high_noise_variance_;
    }
    [[nodiscard]] const Eigen::VectorXd& lowLengthScales() const noexcept
    {
        return low_lengths_;
    }
    [[nodiscard]] const Eigen::VectorXd& discrepancyLengthScales()
        const noexcept
    {
        return discrepancy_lengths_;
    }
    [[nodiscard]] Eigen::Index dimension() const noexcept
    {
        return dim_;
    }

private:
    void initializeDefaultScales();
    [[nodiscard]] bool activeLowStochastic(bool learn_rho,
                                           double rho_val) const noexcept;

    KennedyOHaganConfig config_;
    Eigen::Index dim_ = 0;
    bool has_gradients_ = false;
    bool surface_mode_ = false;
    std::shared_ptr<const priors::SurfacePriorMean> low_surface_;

    Eigen::MatrixXd x_low_;
    Eigen::VectorXd y_low_;
    Eigen::MatrixXd x_high_;
    Eigen::VectorXd y_high_;
    Eigen::VectorXd surface_on_high_;

    double rho_ = 1.0;
    double low_variance_ = 1.0;
    Eigen::VectorXd low_lengths_;
    double discrepancy_variance_ = 1.0;
    Eigen::VectorXd discrepancy_lengths_;
    double low_noise_variance_ = 1e-8;
    double high_noise_variance_ = 1e-8;

    Eigen::VectorXd anchor_low_log_lengths_;
    Eigen::VectorXd anchor_disc_log_lengths_;
    double anchor_low_log_var_ = 0.0;
    double anchor_disc_log_var_ = 0.0;

    EigenMatrix chol_factor_;
    Eigen::VectorXd alpha_;
    double mu_low_ = 0.0;
    double mu_delta_ = 0.0;
    bool decoupled_single_fidelity_ = false;
    bool fitted_ = false;
};

/// Committee merging separate trained GaussianProcessRegression posteriors
/// (for example, carrying a global NEB band GP into a local saddle dimer GP).
class PosteriorCommittee {
public:
    explicit PosteriorCommittee(ExpertMergeRule rule = ExpertMergeRule::RBCM,
                                std::vector<double> weights = {});

    void addExpert(std::shared_ptr<GaussianProcessRegression> expert);

    [[nodiscard]] std::size_t size() const noexcept
    {
        return experts_.size();
    }
    [[nodiscard]] ExpertMergeRule rule() const noexcept
    {
        return rule_;
    }
    void setWeights(std::vector<double> weights);
    [[nodiscard]] const std::vector<double>& weights() const noexcept
    {
        return weights_;
    }

    /// Merge the energy and each gradient component as separate Gaussians
    /// under rule(). The merged gradient need not be the gradient of the
    /// merged energy.
    void predict(const Eigen::VectorXd& positions, double& energy,
                 Eigen::VectorXd& gradient, double& energy_variance,
                 Eigen::VectorXd& gradient_variance) const;

    /// Learn simplex weights across committee members on calibration data.
    Eigen::VectorXd learnWeights(const Observation& calibration_data);

    [[nodiscard]] pot::PotentialWrapper asPotentialWrapper(
        const AtomsConfiguration& configuration) const;

private:
    ExpertMergeRule rule_ = ExpertMergeRule::RBCM;
    std::vector<std::shared_ptr<GaussianProcessRegression>> experts_;
    std::vector<double> weights_;
};

/// A prior that has no meaning for the target it is applied to, such as an
/// expert merge applied to a single GP.
class UnsupportedPriorError : public std::logic_error {
public:
    using std::logic_error::logic_error;
};

/// Prior description. apply(gp) replaces the surface mean, hierarchical
/// length-scale prior and prior kernel of the GP with this expression's,
/// clearing the parts it does not set.
class PriorExpr {
public:
    enum class Kind {
        Zero,
        Surface,
        MultiFidelity,
        ProductOfExperts,
        GeneralizedProductOfExperts,
        BayesianCommittee,
        RobustBayesianCommittee,
        Hierarchical,
        Carry,
    };

    [[nodiscard]] Kind kind() const noexcept
    {
        return kind_;
    }
    [[nodiscard]] const KernelExpr& kernel() const noexcept
    {
        return kernel_;
    }
    [[nodiscard]] const KennedyOHagan* multiFidelity() const noexcept
    {
        return koh_.get();
    }
    [[nodiscard]] const std::vector<double>& expertWeights() const noexcept
    {
        return beta_;
    }

    /// Surface mean of a Surface prior, resolving a named rgpot backend on
    /// atoms; null for every other kind.
    [[nodiscard]] std::shared_ptr<const priors::SurfacePriorMean> surfaceMean(
        const AtomsConfiguration& atoms) const;

    void apply(GaussianProcessRegression& gp) const;
    void apply(atmd::AtomicDimer& dimer, GaussianProcessRegression& band) const;

private:
    friend struct Prior;
    friend PriorExpr operator+(const PriorExpr&, const KernelExpr&);

    Kind kind_ = Kind::Zero;
    std::string backend_;
    double rho_ = 1.0;
    std::shared_ptr<const priors::SurfacePriorMean> surface_;
    std::shared_ptr<const KennedyOHagan> koh_;
    Eigen::VectorXd mu_log_;
    double s2_log_ = 1.0;
    std::vector<double> beta_;
    KernelExpr kernel_;
};

struct Prior {
    [[nodiscard]] static PriorExpr zero();
    [[nodiscard]] static PriorExpr constantMean(double value);
    [[nodiscard]] static PriorExpr linearMean(Eigen::VectorXd slope,
                                              double intercept = 0.0);
    [[nodiscard]] static PriorExpr mean(RgpotLjTag);
    [[nodiscard]] static PriorExpr mean(RgpotEamAlTag);
    [[nodiscard]] static PriorExpr mean(const std::string& rgpot_backend,
                                        double scale = 1.0);
    [[nodiscard]] static PriorExpr mean(
        std::shared_ptr<const priors::SurfacePriorMean> surface);
    [[nodiscard]] static PriorExpr mean(const priors::PriorMeanExpr& surface);
    [[nodiscard]] static PriorExpr multifidelity(double rho, KernelExpr low,
                                                 KernelExpr delta);
    [[nodiscard]] static PriorExpr productOfExperts();
    [[nodiscard]] static PriorExpr generalizedProductOfExperts(
        std::vector<double> beta);
    [[nodiscard]] static PriorExpr bayesianCommittee();
    [[nodiscard]] static PriorExpr robustBayesianCommittee(
        std::vector<double> beta = {});
    [[nodiscard]] static PriorExpr hierarchical(Eigen::VectorXd mu_log,
                                                double s2_log);
    [[nodiscard]] static PriorExpr carryPosterior();
};

[[nodiscard]] PriorExpr operator+(const PriorExpr& prior,
                                  const KernelExpr& kernel);

/// Shared CLI/config prior merge dispatcher. Empty and "off" clear the prior
/// mean, prior kernel and hierarchical prior. physics-lj, physics-eam,
/// physics-morse, physics-zbl, and physics:<backend> install a residual rgpot
/// mean in their place. poe, gpoe, bcm, and rbcm throw UnsupportedPriorError:
/// they merge several models.
void applyPriorMerge(std::string_view name, GaussianProcessRegression& gp);

}  // namespace gpr

#endif  // GPR_PRIOR_ALGEBRA_H_
