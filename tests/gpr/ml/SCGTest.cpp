//
//  SCGTest.cpp
//  gpr_dimer
//
//  Created by Maxim Masterov on 25/11/2020.
//

#include "SCGTest.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../../../gpr/AtomicDimer.h"
#include "../../../gpr/ml/MapLBFGS.h"
#include "../../../gpr/ml/ModeRefitPolicy.h"
#include "gpr/linalg/CanonicalEigen.h"
#include "gpr/ml/gp/StableBasis.h"
#ifdef USE_RGMIN
#include "../../../gpr/ml/RgminOpt.h"
#include "../../../gpr/ml/RgminScg.h"
#endif
#include "../../gpr/ml/GaussianProcessRegressionTest.h"

namespace gpr {
extern double g_max_cond_k;
}

namespace gpr {
namespace tests {
namespace {

struct ScgFixtureData {
    gpr::GaussianProcessRegression model;
    Eigen::VectorXd w;
    Eigen::VectorXd w_ref;
    Eigen::VectorXd y;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    gpr::ScgOptimizationSettings settings;
};

void setupScgFixture(ScgFixtureData& data,
                     const gpr::InputParameters& input_parameters = {})
{
    gpr::EigenMatrix tmp_matrix(14, 7);
    gpr::FieldMatrixd tmp;
    gpr::AtomsConfiguration conf_info;
    gpr::PriorBase parameters;
    gpr::GPRSetup gpr_parameters;
    io::FileManager io_manager;

    data.w.resize(3);
    data.w_ref.resize(3);
    data.y.resize(14);
    data.x.resize(14, 6);
    data.x_ind.resize(14);

    data.model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    // Independent 50-digit joint energy/gradient covariance reference.
    // The NLML gradient norm is below 7e-54 and the smallest Hessian
    // eigenvalue is 0.02656479216489456 at this stationary point.
    data.w_ref << -13.559457521897029, -1.6415731266591899, -3.9835696058204489;
    data.w << -18.7861445569979e+000, -7.02546595438817e+000,
        -7.02546595438817e+000;

    data.y << 0.00000000000000e+000, 370.498489473903e-006,
        22.2174753484639e-003, 21.4452456338877e-003, -22.2402530044595e-003,
        -33.1231900862804e-003, 18.5353722102027e-003, 28.3157675762483e-003,
        -17.3837548235882e-003, -15.8030003032378e-003, 21.9137885404279e-003,
        20.8628464314946e-003, -25.8161071576406e-003, -38.3251019392285e-003;

    tmp.resize((gpr::Index_t)tmp_matrix.rows(),
               (gpr::Index_t)tmp_matrix.cols());
    io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat", tmp);
    tmp_matrix = tmp;
    data.x = tmp_matrix.block(0, 0, 14, 6);
    data.x_ind = tmp_matrix.col(6);

    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ConfigurationFrozen.dat",
        conf_info.atoms_froz_active.positions);

    conf_info.atoms_mov.type.setConstant(0);
    conf_info.atoms_mov.positions = data.x.topRows(1);
    conf_info.atoms_froz_active.type.setConstant(1);
    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = EMPTY;
    conf_info.n_pt = 2;

    data.model.initialize(input_parameters, conf_info);

    data.model.getLikGaussian().setSigma2(10.0000000000000e-009);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    data.model.getSexpAtCovarianceFunction().setPriorParametersGaussian(
        parameters);
    data.model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(
        parameters);
    data.model.getSexpAtCovarianceFunction().setMagnSigma2(
        6.93874748072254e-009);
    data.model.getSexpAtCovarianceFunction().setLengthScale(
        888.953211438594e-006);
    data.model.getSexpAtCovarianceFunction().setConfInfo(conf_info);

    data.model.getConstantCovarianceFunction().setConstSigma2(1.);

    gpr_parameters.jitter_sigma2 = 0.;
    data.model.setParameters(gpr_parameters);

    data.settings.common.check_derivative = false;
    data.settings.lambda_limit = 1e20;
    data.settings.common.max_iter = 400;
    data.settings.common.tolerance_func = 1e-4;
    data.settings.common.tolerance_sol = 1e-4;
    data.settings.common.report_level = 0;
}

gpr::Observation makeTwoPointObservation(const gpr::EigenMatrix& x,
                                         const Eigen::VectorXd& y)
{
    gpr::Observation obs_train;
    obs_train.R.resize(2, 6);
    obs_train.E.resize(1, 2);
    obs_train.G.resize(2, 6);
    obs_train.R = x.topRows(2);
    obs_train.E(0, 0) = y(0);
    obs_train.E(0, 1) = y(1);
    for (int dim = 0; dim < 6; ++dim) {
        obs_train.G(0, dim) = y(2 + 2 * dim);
        obs_train.G(1, dim) = y(3 + 2 * dim);
    }
    return obs_train;
}

struct BarrierCurvatureProbe {
    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        eg.energy = 0.0;
        eg.gradient = Eigen::VectorXd::Zero(w.size());
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double& curvature)
    {
        curvature = 0.0;
        return true;
    }
};

struct NonFiniteProbeEnergyHolder {
    bool saw_retried_probe = false;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        if (w.size() == 0) {
            eg.energy = std::numeric_limits<double>::infinity();
            return;
        }

        if (std::fabs(w(0)) < 1.0e-15) {
            eg.energy = 1.0;
            eg.gradient(0) = 1.0;
            return;
        }

        if (w(0) < -1.5e-4) {
            saw_retried_probe = true;
            eg.energy = 1.0 + w(0);
            eg.gradient(0) = 0.5;
            return;
        }

        eg.energy = std::numeric_limits<double>::infinity();
        eg.gradient.setZero();
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double&)
    {
        return false;
    }
};

struct LineSearchObjectiveValueHolder {
    int objective_value_calls = 0;
    int energy_gradient_calls = 0;

    static double objective(const Eigen::VectorXd& w)
    {
        const double x = w(0);
        if (x > 0.75) return 1.2;
        if (x > 0.375) return 1.1;
        return (x - 0.25) * (x - 0.25);
    }

    static double gradientValue(const Eigen::VectorXd& w)
    {
        const double x = w(0);
        if (std::fabs(x) < 1.0e-15) return -1.0;
        if (x > 0.375) return 1.0;
        return 2.0 * (x - 0.25);
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        ++objective_value_calls;
        return objective(w);
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = objective(w);
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = gradientValue(w);
    }
};

struct LineSearchGradientAfterEnergyHolder {
    int objective_value_calls = 0;
    int energy_gradient_calls = 0;
    int gradient_after_energy_calls = 0;

    static double objective(const Eigen::VectorXd& w)
    {
        return LineSearchObjectiveValueHolder::objective(w);
    }

    static double gradientValue(const Eigen::VectorXd& w)
    {
        return LineSearchObjectiveValueHolder::gradientValue(w);
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        ++objective_value_calls;
        return objective(w);
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = objective(w);
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = gradientValue(w);
    }

    bool evaluateGradientAfterEnergy(const Eigen::VectorXd& w,
                                     const gpr::EigenMatrix&,
                                     const Eigen::VectorXd&,
                                     const Eigen::VectorXd&,
                                     Eigen::VectorXd& gradient)
    {
        ++gradient_after_energy_calls;
        gradient = Eigen::VectorXd::Zero(w.size());
        gradient(0) = gradientValue(w);
        return true;
    }
};

struct CurvatureSeededLineSearchHolder {
    int objective_value_calls = 0;
    int energy_gradient_calls = 0;
    int curvature_calls = 0;

    static double objective(const Eigen::VectorXd& w)
    {
        const double x = w(0);
        return (x - 1.0) * (x - 1.0);
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        ++objective_value_calls;
        return objective(w);
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = objective(w);
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = 2.0 * (w(0) - 1.0);
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        ++curvature_calls;
        curvature = 2.0 * direction.squaredNorm();
        return true;
    }
};

struct OffsetQuadraticHolder {
    double offset = 0.0;
    double curvature = 1.0;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        eg.energy = offset + 0.5 * curvature * w.squaredNorm();
        eg.gradient = curvature * w;
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd& direction,
                                      double& value)
    {
        value = curvature * direction.squaredNorm();
        return true;
    }
};

struct StationaryInitialMapHolder {
    int objective_value_calls = 0;
    int energy_gradient_calls = 0;
    int curvature_calls = 0;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = 1.0;
        eg.gradient = Eigen::VectorXd::Zero(w.size());
    }

    double evaluateEnergy(const Eigen::VectorXd&, const gpr::EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        ++objective_value_calls;
        return 1.0;
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double& curvature)
    {
        ++curvature_calls;
        curvature = 1.0;
        return true;
    }
};

struct BarrierInteriorMapHolder {
    int energy_gradient_calls = 0;
    double barrier_strength = 0.25;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd& y,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = 0.0;
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        if (w.size() == 0 || y.size() == 0) return;

        const double y_mean = y.mean();
        const double y_var = (y.array() - y_mean).square().mean();
        const double signal_variance = y_var;
        const double max_log_magnSigma2 =
            std::max(std::log(2.0), std::log(100.0 * signal_variance));
        const double gap = max_log_magnSigma2 - w(0);
        const double sigma_m_sq = std::exp(w(0));
        const double half_cauchy_A_sq = 2.0 * signal_variance;
        const double prior_grad =
            barrier_strength *
            (sigma_m_sq / (half_cauchy_A_sq + sigma_m_sq) - 0.5);
        const double barrier_grad = barrier_strength / gap;
        eg.gradient(0) = -(prior_grad + barrier_grad);
    }
};

struct FirstTrialAcceptedObjectiveValueHolder {
    int objective_value_calls = 0;
    int energy_gradient_calls = 0;

    static double objective(const Eigen::VectorXd& w)
    {
        const double x = w(0);
        if (std::fabs(x) < 1.0e-15) return 1.0;
        return (x - 0.5) * (x - 0.5);
    }

    static double gradientValue(const Eigen::VectorXd& w)
    {
        if (std::fabs(w(0)) < 1.0e-15) return -0.5;
        return 2.0 * (w(0) - 0.5);
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        ++objective_value_calls;
        return objective(w);
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = objective(w);
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = gradientValue(w);
    }
};

struct FirstTrialAcceptedGradientAfterEnergyHolder {
    int objective_value_calls = 0;
    int energy_gradient_calls = 0;
    int gradient_after_energy_calls = 0;

    static double objective(const Eigen::VectorXd& w)
    {
        return FirstTrialAcceptedObjectiveValueHolder::objective(w);
    }

    static double gradientValue(const Eigen::VectorXd& w)
    {
        return FirstTrialAcceptedObjectiveValueHolder::gradientValue(w);
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        ++objective_value_calls;
        return objective(w);
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = objective(w);
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = gradientValue(w);
    }

    bool evaluateGradientAfterEnergy(const Eigen::VectorXd& w,
                                     const gpr::EigenMatrix&,
                                     const Eigen::VectorXd&,
                                     const Eigen::VectorXd&,
                                     Eigen::VectorXd& gradient)
    {
        ++gradient_after_energy_calls;
        gradient = Eigen::VectorXd::Zero(w.size());
        gradient(0) = gradientValue(w);
        return true;
    }
};

struct NonmonotoneLineSearchHolder {
    int objective_value_calls = 0;
    int energy_gradient_calls = 0;

    static double objective(const Eigen::VectorXd& w)
    {
        const double x = w(0);
        if (x < 0.5) return 10.0;
        if (x < 1.5) return 1.0 + (x - 1.0) * (x - 1.0);
        return 5.0 + (x - 2.0) * (x - 2.0);
    }

    static double gradientValue(const Eigen::VectorXd& w)
    {
        const double x = w(0);
        if (x < 1.5) return -1.0;
        return 2.0 * (x - 2.0);
    }

    double evaluateEnergy(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        ++objective_value_calls;
        return objective(w);
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = objective(w);
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = gradientValue(w);
    }
};

struct LineSearchNoObjectiveValueHolder {
    int energy_gradient_calls = 0;

    static double objective(const Eigen::VectorXd& w)
    {
        const double x = w(0);
        if (std::fabs(x) < 1.0e-15) return 1.0;
        return (x - 0.5) * (x - 0.5);
    }

    static double gradientValue(const Eigen::VectorXd& w)
    {
        if (std::fabs(w(0)) < 1.0e-15) return -0.5;
        return 2.0 * (w(0) - 0.5);
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = objective(w);
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = gradientValue(w);
    }
};

struct OneDimensionalQuadraticHolder {
    int energy_gradient_calls = 0;

    static double objective(const Eigen::VectorXd& w)
    {
        const double residual = w(0) - 1.0;
        return 2.0 * residual * residual;
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++energy_gradient_calls;
        eg.energy = objective(w);
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = 4.0 * (w(0) - 1.0);
    }
};

struct LengthscaleSubspaceBowl {
    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        curvature = direction.squaredNorm();
        return true;
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        const Eigen::Vector3d target(0.0, 1.0, 2.0);
        eg.gradient = w - target;
        eg.energy = 0.5 * eg.gradient.squaredNorm();
    }
};

struct CoupledLengthscaleSubspaceBowl {
    Eigen::Matrix2d hessian()
    {
        Eigen::Matrix2d value;
        value << 4.0, 2.0, 2.0, 4.0;
        return value;
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++gpr::PhaseTimers::objective_count;
        eg.gradient = hessian() * w;
        eg.energy = 0.5 * w.dot(eg.gradient);
    }

    bool assembleExactHessian(const Eigen::VectorXd&, const gpr::EigenMatrix&,
                              const Eigen::VectorXd&, int parameters,
                              Eigen::MatrixXd& result)
    {
        if (parameters != 2) return false;
        result = hessian();
        return true;
    }
};

struct RejectedTrialObjective {
    int evaluations = 0;
    bool reject_initial = false;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++evaluations;
        eg.energy = reject_initial || w(0) != 0.0
                        ? std::numeric_limits<double>::infinity()
                        : 0.0;
        eg.gradient = Eigen::VectorXd::Constant(1, -1.0);
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        curvature = direction.squaredNorm();
        return true;
    }
};

template <typename Optimizer>
void checkSuppliedMapObjective(Optimizer& optimizer)
{
    LengthscaleSubspaceBowl objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    settings.common.report_level = 0;
    settings.lambda = 1.0;
    optimizer.setAlgorithmSettings(settings);
    funcmin::MapObjectiveConfig cfg;
    cfg.signal_variance = 3.0;
    cfg.barrier_strength = 0.2;
    cfg.weight_mode = gpr::MapPriorWeightMode::Full;
    cfg.use_magn_ceiling = true;
    cfg.max_log_magnSigma2 = std::log(300.0);
    cfg.active_parameters = {true, false, false};
    const auto derivative = [](double amplitude) {
        const double magnitude = std::exp(amplitude);
        return amplitude + magnitude / (6.0 + magnitude) - 0.5 +
               0.2 / (std::log(300.0) - amplitude);
    };
    double lower = -2.0, upper = 1.0;
    ASSERT_LT(derivative(lower), 0.0);
    ASSERT_GT(derivative(upper), 0.0);
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double middle = 0.5 * (lower + upper);
        if (derivative(middle) > 0.0)
            upper = middle;
        else
            lower = middle;
    }
    Eigen::VectorXd theta(3);
    theta << -1.0, 1.0, 2.0;
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd index(0);
    const Eigen::VectorXd y = (Eigen::Vector2d() << 0.0, 2.0).finished();
    optimizer.optimize(x, index, y, theta,
                       &LengthscaleSubspaceBowl::evaluateEnergyAndGradient,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    ASSERT_FALSE(optimizer.failedOptim);
    EXPECT_NEAR(theta(0), 0.5 * (lower + upper), 1e-5);
    EXPECT_LT(std::abs(derivative(theta(0))), 1e-5);
    EXPECT_EQ(theta(1), 1.0);
    EXPECT_EQ(theta(2), 2.0);
}

template <typename Optimizer>
void checkFixedLengthscaleSubspace(Optimizer& optimizer)
{
    LengthscaleSubspaceBowl objective;
    gpr::ScgOptimizationSettings settings;
    settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;
    settings.common.max_iter = 200;
    settings.common.tolerance_func = 1e-12;
    settings.common.tolerance_sol = 1e-12;
    settings.active_parameters = {true, true, false};
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta(3);
    theta << 3.0, -4.0, -5.0;
    const gpr::EigenMatrix x = gpr::EigenMatrix::Zero(1, 1);
    const Eigen::VectorXd index = Eigen::VectorXd::Zero(1);
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(1);
    optimizer.optimize(x, index, y, theta,
                       &LengthscaleSubspaceBowl::evaluateEnergyAndGradient,
                       objective, 0.0);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_NEAR(theta(0), 0.0, 1e-5);
    EXPECT_NEAR(theta(1), 1.0, 1e-5);
    EXPECT_EQ(theta(2), -5.0);

    settings.active_parameters.clear();
    optimizer.setAlgorithmSettings(settings);
    optimizer.optimize(x, index, y, theta,
                       &LengthscaleSubspaceBowl::evaluateEnergyAndGradient,
                       objective, 0.0);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_NEAR(theta(2), 2.0, 1e-5);
}

}  // namespace

SCGTest::SCGTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

SCGTest::~SCGTest() { }

TEST_F(SCGTest, optimization)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;
    data.settings.common.tolerance_func = 1e-8;
    data.settings.common.tolerance_sol = 1e-8;

    scg.setAlgorithmSettings(data.settings);

    scg.optimize(data.x, data.x_ind, data.y, data.w,
                 &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                 data.model, /*current barrier strength*/ 0);

    Eigen::VectorXd final_grad(data.w.size());
    double final_energy = 0.0;
    gpr::EnergyAndGradient final_eg(final_energy, final_grad);
    data.model.evaluateEnergyAndGradient(data.w, data.x, data.x_ind, data.y,
                                         final_eg);
    EXPECT_FALSE(scg.failedOptim);
    EXPECT_FALSE(scg.exhaustedIterationBudget);
    EXPECT_LT(final_grad.norm(), 1e-3);

    constexpr double reference_tol = 1e-4;
    for (gpr::Index_t n = 0; n < data.w_ref.rows(); ++n)
        EXPECT_LE(std::fabs(data.w(n) - data.w_ref(n)), reference_tol)
            << "Components of the result vector are not "
               "equal to the expected ones. actual="
            << data.w(n) << " reference=" << data.w_ref(n)
            << " final_energy=" << final_energy
            << " final_grad_norm=" << final_grad.norm();
}

TEST_F(SCGTest, IterationBudgetSetsExhaustedFlag)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;
    data.settings.common.max_iter = 1;
    data.settings.common.tolerance_func = 1e-12;
    data.settings.common.tolerance_sol = 1e-12;
    data.settings.common.report_level = 0;
    scg.setAlgorithmSettings(data.settings);
    scg.optimize(data.x, data.x_ind, data.y, data.w,
                 &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                 data.model, /*current barrier strength*/ 0);
    EXPECT_TRUE(scg.failedOptim);
    EXPECT_TRUE(scg.exhaustedIterationBudget);
}

TEST_F(SCGTest, NoIterationLimitConverges)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;
    data.settings.common.tolerance_func = 1e-8;
    data.settings.common.tolerance_sol = 1e-8;
    data.settings.common.max_iter = 0;
    scg.setAlgorithmSettings(data.settings);
    scg.optimize(data.x, data.x_ind, data.y, data.w,
                 &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                 data.model, 0.0);
    ASSERT_FALSE(scg.failedOptim);
    EXPECT_FALSE(scg.exhaustedIterationBudget);
    EXPECT_LT((data.w - data.w_ref).norm(), 1e-4);
}

TEST_F(SCGTest, InvalidTrialsHonorTheDampingLimitWithoutIterationCap)
{
    RejectedTrialObjective objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 0;
    settings.common.report_level = 0;
    settings.lambda = 1.0;
    settings.lambda_limit = 100.0;
    scg.setAlgorithmSettings(settings);
    Eigen::VectorXd w = Eigen::VectorXd::Zero(1);
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd empty(0);
    scg.optimize(x, empty, empty, w,
                 &RejectedTrialObjective::evaluateEnergyAndGradient, objective,
                 0.0);
    EXPECT_TRUE(scg.failedOptim);
    EXPECT_FALSE(scg.exhaustedIterationBudget);
    EXPECT_EQ(objective.evaluations, 5);
    EXPECT_EQ(w(0), 0.0);
}

TEST_F(SCGTest, InvalidInitialObjectiveFailsWithoutIterationCap)
{
    RejectedTrialObjective objective;
    objective.reject_initial = true;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 0;
    settings.common.report_level = 0;
    scg.setAlgorithmSettings(settings);
    Eigen::VectorXd w = Eigen::VectorXd::Zero(1);
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd empty(0);
    scg.optimize(x, empty, empty, w,
                 &RejectedTrialObjective::evaluateEnergyAndGradient, objective,
                 0.0);
    EXPECT_TRUE(scg.failedOptim);
    EXPECT_FALSE(scg.exhaustedIterationBudget);
    EXPECT_EQ(objective.evaluations, 1);
    EXPECT_EQ(w(0), 0.0);
}

struct BoxDomainObjective {
    int outside_evaluations = 0;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& result)
    {
        if (w(0) < 0.0) ++outside_evaluations;
        result.energy = 0.5 * (w(0) + 1.0) * (w(0) + 1.0);
        result.gradient = Eigen::VectorXd::Constant(1, w(0) + 1.0);
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        curvature = direction.squaredNorm();
        return true;
    }
};

template <typename Optimizer>
void checkScgRespectsObjectiveDomain(Optimizer& optimizer)
{
    BoxDomainObjective objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 0;
    settings.common.report_level = 0;
    settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;
    optimizer.setAlgorithmSettings(settings);
    funcmin::MapObjectiveConfig domain;
    domain.parameter_lower = Eigen::VectorXd::Zero(1);
    domain.parameter_upper =
        Eigen::VectorXd::Constant(1, std::numeric_limits<double>::infinity());
    Eigen::VectorXd w = Eigen::VectorXd::Constant(1, 0.25);
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd empty(0);
    optimizer.optimize(x, empty, empty, w,
                       &BoxDomainObjective::evaluateEnergyAndGradient,
                       objective, 0.0, empty, &domain);
    EXPECT_EQ(objective.outside_evaluations, 0);
    EXPECT_GE(w(0), 0.0);
    EXPECT_FALSE(optimizer.exhaustedIterationBudget);
}

TEST_F(SCGTest, ObjectiveDomainRejectsTrialsBeforeCovarianceWork)
{
    checkScgRespectsObjectiveDomain(scg);
}

struct MapDomainObjective {
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();
    double target = 0.0;
    int outside_evaluations = 0;
    int combined_evaluations = 0;
    int energy_evaluations = 0;
    int reused_gradients = 0;

    void observe(const Eigen::VectorXd& w)
    {
        if (!w.allFinite() || w(0) < lower || w(0) > upper)
            ++outside_evaluations;
    }

    double value(const Eigen::VectorXd& w) const
    {
        return 0.5 * (w(0) - target) * (w(0) - target);
    }

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& result)
    {
        observe(w);
        ++combined_evaluations;
        result.energy = value(w);
        result.gradient = Eigen::VectorXd::Constant(1, w(0) - target);
    }
};

struct MapDomainValueObjective : MapDomainObjective {
    double evaluateEnergy(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        observe(w);
        ++energy_evaluations;
        return value(w);
    }
};

struct MapDomainReuseObjective : MapDomainValueObjective {
    bool evaluateGradientAfterEnergy(const Eigen::VectorXd& w,
                                     const gpr::EigenMatrix&,
                                     const Eigen::VectorXd&,
                                     const Eigen::VectorXd&,
                                     Eigen::VectorXd& gradient)
    {
        observe(w);
        ++reused_gradients;
        gradient = Eigen::VectorXd::Constant(1, w(0) - target);
        return true;
    }
};

template <typename Objective>
void checkMapLbfgsDomainCallbacks()
{
    for (const double direction: {-1.0, 1.0}) {
        SCOPED_TRACE(direction);
        Objective objective;
        objective.target = direction;
        if (direction < 0.0)
            objective.lower = 0.0;
        else
            objective.upper = 0.0;
        funcmin::MapObjectiveConfig domain;
        domain.parameter_lower = Eigen::VectorXd::Constant(1, objective.lower);
        domain.parameter_upper = Eigen::VectorXd::Constant(1, objective.upper);
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = 8;
        settings.common.report_level = 0;
        settings.common.tolerance_func = 0.0;
        settings.common.tolerance_sol = 0.0;
        funcmin::MapLBFGS optimizer;
        optimizer.setAlgorithmSettings(settings);
        Eigen::VectorXd w = Eigen::VectorXd::Constant(1, -0.25 * direction);
        const double initial_energy = objective.value(w);
        const gpr::EigenMatrix x(0, 0);
        const Eigen::VectorXd empty(0);
        optimizer.optimize(x, empty, empty, w,
                           &Objective::evaluateEnergyAndGradient, objective,
                           0.0, empty, &domain);
        EXPECT_EQ(objective.outside_evaluations, 0);
        EXPECT_GE(w(0), objective.lower);
        EXPECT_LE(w(0), objective.upper);
        EXPECT_LT(objective.value(w), initial_energy);
        EXPECT_FALSE(optimizer.failedOptim);
        EXPECT_GT(objective.combined_evaluations, 0);
        if constexpr (std::is_base_of_v<MapDomainValueObjective, Objective>)
            EXPECT_GT(objective.energy_evaluations, 0);
        if constexpr (std::is_base_of_v<MapDomainReuseObjective, Objective>)
            EXPECT_GT(objective.reused_gradients, 0);
    }
}

TEST_F(SCGTest, mapLbfgsDomainGuardsCombinedCallbacks)
{
    checkMapLbfgsDomainCallbacks<MapDomainObjective>();
}

TEST_F(SCGTest, mapLbfgsDomainGuardsEnergyOnlyCallbacks)
{
    checkMapLbfgsDomainCallbacks<MapDomainValueObjective>();
}

TEST_F(SCGTest, mapLbfgsDomainGuardsReusedGradientCallbacks)
{
    checkMapLbfgsDomainCallbacks<MapDomainReuseObjective>();
}

TEST_F(SCGTest, mapLbfgsInvalidInitialDomainNeverInvokesTheObjective)
{
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const int scenario: {0, 1, 2, 3, 4, 5}) {
        SCOPED_TRACE(scenario);
        MapDomainReuseObjective objective;
        funcmin::MapObjectiveConfig domain;
        domain.parameter_lower = Eigen::VectorXd::Constant(1, -infinity);
        domain.parameter_upper = Eigen::VectorXd::Constant(1, infinity);
        Eigen::VectorXd w = Eigen::VectorXd::Zero(1);
        switch (scenario) {
            case 0:
                domain.parameter_lower(0) = 1.0;
                break;
            case 1:
                domain.parameter_upper(0) = -1.0;
                break;
            case 2:
                domain.parameter_lower(0) = nan;
                break;
            case 3:
                domain.parameter_upper(0) = nan;
                break;
            case 4:
                domain.parameter_lower = Eigen::VectorXd::Zero(2);
                break;
            case 5:
                domain.parameter_upper = Eigen::VectorXd::Zero(2);
                break;
        }
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = 1;
        settings.common.report_level = 0;
        funcmin::MapLBFGS optimizer;
        optimizer.setAlgorithmSettings(settings);
        const gpr::EigenMatrix x(0, 0);
        const Eigen::VectorXd empty(0);
        optimizer.optimize(x, empty, empty, w,
                           &MapDomainReuseObjective::evaluateEnergyAndGradient,
                           objective, 0.0, empty, &domain);
        EXPECT_TRUE(optimizer.failedOptim);
        EXPECT_EQ(w(0), 0.0);
        EXPECT_EQ(objective.combined_evaluations, 0);
        EXPECT_EQ(objective.energy_evaluations, 0);
        EXPECT_EQ(objective.reused_gradients, 0);
    }
}

#ifdef USE_RGMIN
TEST_F(SCGTest, RgminObjectiveDomainRejectsTrialsBeforeCovarianceWork)
{
    funcmin::RgminScg optimizer;
    checkScgRespectsObjectiveDomain(optimizer);
}

TEST_F(SCGTest, RgminFireRespectsTheSuppliedObjectiveDomain)
{
    for (const auto method: {RGMIN_FIRE, RGMIN_FIRE2}) {
        BoxDomainObjective objective;
        funcmin::RgminOpt optimizer;
        optimizer.setMethod(method);
        ScgOptimizationSettings settings;
        settings.common.max_iter = 0;
        optimizer.setAlgorithmSettings(settings);
        funcmin::MapObjectiveConfig domain;
        domain.parameter_lower = Eigen::VectorXd::Zero(1);
        domain.parameter_upper = Eigen::VectorXd::Constant(
            1, std::numeric_limits<double>::infinity());
        Eigen::VectorXd theta = Eigen::VectorXd::Constant(1, 0.25);
        const EigenMatrix x(0, 0);
        const Eigen::VectorXd empty(0);
        optimizer.optimize(x, empty, empty, theta,
                           &BoxDomainObjective::evaluateEnergyAndGradient,
                           objective, 0.0, empty, &domain);
        EXPECT_FALSE(optimizer.failedOptim);
        EXPECT_FALSE(optimizer.exhaustedIterationBudget);
        EXPECT_EQ(objective.outside_evaluations, 0);
        EXPECT_DOUBLE_EQ(theta(0), 0.0);
    }
}

TEST_F(SCGTest, RgminFireRespectsTheAmplitudeBarrierDomain)
{
    struct AmplitudeObjective {
        int outside_evaluations = 0;
        void evaluateEnergyAndGradient(const Eigen::VectorXd& theta,
                                       const EigenMatrix&,
                                       const Eigen::VectorXd&,
                                       const Eigen::VectorXd&,
                                       EnergyAndGradient& result)
        {
            if (!(theta(0) < 1.0)) ++outside_evaluations;
            const double gradient = theta(0) - 2.0;
            result.energy = 0.5 * gradient * gradient;
            result.gradient = Eigen::VectorXd::Constant(1, gradient);
        }
    };
    for (const auto method: {RGMIN_FIRE, RGMIN_FIRE2}) {
        AmplitudeObjective objective;
        funcmin::RgminOpt optimizer;
        optimizer.setMethod(method);
        ScgOptimizationSettings settings;
        settings.common.max_iter = 0;
        optimizer.setAlgorithmSettings(settings);
        funcmin::MapObjectiveConfig domain;
        domain.use_magn_ceiling = true;
        domain.max_log_magnSigma2 = 1.0;
        Eigen::VectorXd theta = Eigen::VectorXd::Zero(1);
        const EigenMatrix x(0, 0);
        const Eigen::VectorXd empty(0);
        optimizer.optimize(x, empty, empty, theta,
                           &AmplitudeObjective::evaluateEnergyAndGradient,
                           objective, 0.0, empty, &domain);
        EXPECT_FALSE(optimizer.failedOptim);
        EXPECT_FALSE(optimizer.exhaustedIterationBudget);
        EXPECT_EQ(objective.outside_evaluations, 0);
        EXPECT_LT(theta(0), 1.0);
        EXPECT_NEAR(theta(0), 1.0, 1e-12);
    }
}

TEST_F(SCGTest, ConstantKernelPreservesMapPrecisionAcrossObjectivePaths)
{
    const Eigen::Vector3d theta(-13.613927155640024, -1.9463815018658307,
                                -3.9978521573986193);
    for (int path = 0; path < 3; ++path) {
        SCOPED_TRACE(path);
        ScgFixtureData data;
        setupScgFixture(data);
        double energy = 0.0;
        Eigen::VectorXd gradient(3);
        gpr::EnergyAndGradient objective(energy, gradient);
        if (path == 0) {
            data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind,
                                                 data.y, objective);
        } else if (path == 1) {
            gpr::TrainingKernelGeometry geometry;
            ASSERT_TRUE(data.model.prepareTrainingKernelGeometry(
                data.x, data.x_ind, geometry));
            data.model.evaluateEnergyAndGradientFromGeometry(
                theta, geometry, data.x, data.x_ind, data.y, objective);
        } else {
            data.model.evaluateEnergyAndGradientLocal(theta, data.x, data.x_ind,
                                                      data.y, objective);
        }
        funcmin::MapObjectiveConfig map;
        map.signal_variance = 1e-6;
        map.barrier_strength = 0.0041;
        map.lengthscale_rho0.resize(2);
        map.lengthscale_rho0 << 2.0011508421172393e-6, 0.0013979104939210466;
        funcmin::applyMapPenalty(theta, map, energy, &gradient);
        // Independent 50-digit joint-kernel value and stationary point.
        EXPECT_NEAR(energy, -43.273646068866988837, 1e-11);
        EXPECT_LT(gradient.norm(), 1e-6);
    }
}

TEST_F(SCGTest, ConstantKernelLocalHessianMatchesHighPrecisionReference)
{
    ScgFixtureData data;
    setupScgFixture(data);
    const Eigen::Vector3d theta(-13.613927155640024, -1.9463815018658307,
                                -3.9978521573986193);
    data.model.setParameters(theta);
    data.model.setHssvdBackend(false);
    Eigen::MatrixXd hessian;
    ASSERT_TRUE(data.model.assembleExactHessianLocalDense(
        data.x_ind, data.x, data.y, theta.size(), hessian));
    funcmin::MapObjectiveConfig map;
    map.signal_variance = 1e-6;
    map.barrier_strength = 0.0041;
    map.lengthscale_rho0.resize(2);
    map.lengthscale_rho0 << 2.0011508421172393e-6, 0.0013979104939210466;
    for (Eigen::Index i = 0; i < theta.size(); ++i)
        hessian(i, i) += funcmin::mapPenaltyDirectionalCurvature(
            theta, Eigen::Vector3d::Unit(i), map);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(hessian);
    ASSERT_EQ(spectrum.info(), Eigen::Success);
    const Eigen::Vector3d reference(0.089467352802992282, 0.67874982891899508,
                                    63.083116750002581);
    for (Eigen::Index i = 0; i < reference.size(); ++i)
        EXPECT_NEAR(spectrum.eigenvalues()(i), reference(i), 1e-8);
}

TEST_F(SCGTest, StalledScgUsesRgminToConverge)
{
    ScgFixtureData data;
    gpr::InputParameters fit_settings;
    fit_settings.tolerance_func.value = 1e-6;
    fit_settings.tolerance_sol.value = 1e-6;
    setupScgFixture(data, fit_settings);
    data.model.setScgDampingLimitForTesting(1e-30);
    data.model.setLaplaceSkipScgThreshold(0.0);
    const gpr::Observation training = makeTwoPointObservation(data.x, data.y);
    data.model.optimize(training);
    EXPECT_TRUE(data.model.lastScgFallbackUsedForTesting());
    ASSERT_FALSE(data.model.failedOptim());
    const Eigen::VectorXd fitted =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    double energy = 0.0;
    Eigen::VectorXd gradient(fitted.size());
    gpr::EnergyAndGradient objective(energy, gradient);
    data.model.evaluateEnergyAndGradient(fitted, data.x, data.x_ind, data.y,
                                         objective);
    // Independent 50-digit joint-kernel MAP reference. The model's two
    // descriptor spreads set the prior anchors in inverse-distance units.
    funcmin::MapObjectiveConfig map;
    map.signal_variance = 1e-6;
    map.barrier_strength = 0.0041;
    map.lengthscale_rho0.resize(2);
    map.lengthscale_rho0 << 2.0011508421172393e-6, 0.0013979104939210466;
    funcmin::applyMapPenalty(fitted, map, energy, &gradient);
    const Eigen::Vector3d reference(-13.613927155640024, -1.9463815018658307,
                                    -3.9978521573986193);
    EXPECT_LT(gradient.norm(), 1e-3);
    EXPECT_LT((fitted - reference).norm(), 1e-4);
}

TEST_F(SCGTest, RgminScgNoIterationLimitConverges)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;
    data.settings.common.tolerance_func = 1e-8;
    data.settings.common.tolerance_sol = 1e-8;
    data.settings.common.max_iter = 0;
    funcmin::RgminScg optimizer;
    optimizer.setAlgorithmSettings(data.settings);
    optimizer.optimize(
        data.x, data.x_ind, data.y, data.w,
        &gpr::GaussianProcessRegression::evaluateEnergyAndGradient, data.model,
        0.0);
    ASSERT_FALSE(optimizer.failedOptim);
    EXPECT_FALSE(optimizer.exhaustedIterationBudget);
    EXPECT_LT((data.w - data.w_ref).norm(), 1e-4);
}

TEST_F(SCGTest, RgminScgReportsItsStepsWhenAStopRequestFollowsTheRun)
{
    // A stop request raised once the minimizer has returned takes the early
    // return after the run, with every step already taken. Those steps are
    // the fit's work and must be reported. rgmin fills its report on
    // success only, so a run that ends in an error status reports none.
    auto run = [](int stop_after_polls, int& polls) {
        ScgFixtureData data;
        setupScgFixture(data);
        data.settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;
        data.settings.common.tolerance_func = 1e-8;
        data.settings.common.tolerance_sol = 1e-8;
        data.settings.common.max_iter = 0;
        data.settings.common.report_level = 0;
        data.settings.common.stop_requested = [&polls, stop_after_polls] {
            return ++polls > stop_after_polls;
        };
        funcmin::RgminScg optimizer;
        optimizer.setAlgorithmSettings(data.settings);
        optimizer.optimize(
            data.x, data.x_ind, data.y, data.w,
            &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
            data.model, 0.0);
        return std::make_pair(optimizer.failedOptim,
                              optimizer.completedIterations);
    };

    int free_polls = 0;
    const auto free_run = run(std::numeric_limits<int>::max(), free_polls);
    ASSERT_FALSE(free_run.first);
    // Scalar Eigen's summation order replaces packet order in the
    // finite-difference curvature products, so this fixture takes 58 steps
    // where packet order took 54. The run still succeeds. The objective
    // polls the stop request once per evaluation and the optimizer once
    // after the run.
    EXPECT_EQ(free_run.second, 58);

    int stopped_polls = 0;
    const auto stopped_run = run(free_polls - 1, stopped_polls);
    EXPECT_TRUE(stopped_run.first);
    EXPECT_EQ(stopped_run.second, 58);
}

TEST_F(SCGTest, ClassicGpFitIsStationaryForTheModelPrior)
{
    for (const auto profile:
         {gpr::GPModelProfile::GPRD_ZBL, gpr::GPModelProfile::CHEMGP}) {
        ScgFixtureData data;
        gpr::InputParameters fit_settings;
        fit_settings.tolerance_func.value = 1e-6;
        fit_settings.tolerance_sol.value = 1e-6;
        setupScgFixture(data, fit_settings);
        data.model.setModelProfile(profile);
        data.model.setScgDampingLimitForTesting(1e-30);
        data.model.setLaplaceSkipScgThreshold(0.0);
        data.model.optimize(makeTwoPointObservation(data.x, data.y));
        EXPECT_TRUE(data.model.lastScgFallbackUsedForTesting());
        ASSERT_FALSE(data.model.failedOptim());

        const Eigen::VectorXd fitted =
            data.model.getSexpAtCovarianceFunction().combineParameters();
        double energy = 0.0;
        Eigen::VectorXd gradient(fitted.size());
        gpr::EnergyAndGradient objective(energy, gradient);
        data.model.evaluateEnergyAndGradient(fitted, data.x, data.x_ind, data.y,
                                             objective);
        EXPECT_LT(gradient.norm(), 1e-3);
    }
}

TEST_F(SCGTest, TrustedModeRefitPreservesBackgroundThroughOptimize)
{
    ScgFixtureData data;
    setupScgFixture(data);
    const auto configuration =
        data.model.getSexpAtCovarianceFunction().getConfInfo();
    auto history = makeTwoPointObservation(data.x, data.y);
    data.model.optimize(history);
    ASSERT_FALSE(data.model.failedOptim());
    const auto rebuilds = data.model.fullDataRebuildsForTesting();
    const auto theta =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    const double mean = data.model.outputMean();
    const double scale = data.model.outputScale();
    gpr::Observation oracle;
    oracle.R = history.R.bottomRows(1);
    oracle.R(0, 0) += 1e-4;
    oracle.R(0, 3) += 1e-4;
    data.model.calculatePotentialDispatched(oracle);
    gpr::Coord mode = gpr::Coord::Zero(1, 6);
    mode(0, 0) = mode(0, 3) = std::sqrt(0.5);
    data.model.setActivePosteriorRefits(true);
    ASSERT_TRUE(data.model.configureModeRefit(oracle, mode, 1.0));
    ASSERT_TRUE(data.model.hasPendingActivePosteriorRefit());
    history.R.conservativeResize(3, 6);
    history.G.conservativeResize(3, 6);
    history.E.conservativeResize(1, 3);
    history.R.row(2) = oracle.R;
    history.G.row(2) = oracle.G;
    history.E(0, 2) = oracle.E(0, 0);
    data.model.setHyperparameters(history, configuration, false, false, false);
    EXPECT_EQ(data.model.outputMean(), mean);
    EXPECT_EQ(data.model.outputScale(), scale);
    data.model.optimize(history);
    ASSERT_TRUE(data.model.hasActivePosterior());
    EXPECT_EQ(data.model.activePosteriorObservationCount(), 1);
    EXPECT_EQ(data.model.fullDataRebuildsForTesting(), rebuilds);
    EXPECT_EQ(
        (data.model.getSexpAtCovarianceFunction().combineParameters() - theta)
            .norm(),
        0.0);

    oracle.G.array() += 100.0;
    EXPECT_FALSE(data.model.configureModeRefit(oracle, mode, 1.0));
    EXPECT_FALSE(data.model.hasPendingActivePosteriorRefit());
    data.model.setHyperparameters(history, configuration, false, false, false);
    data.model.optimize(history);
    EXPECT_FALSE(data.model.hasActivePosterior());
    EXPECT_GT(data.model.fullDataRebuildsForTesting(), rebuilds);
}
#endif

TEST_F(SCGTest, RepeatedRefitsConvergeWithoutIterationCaps)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.model.setScgMaxIterationsForTesting(400);
    data.model.setLaplaceSkipScgThreshold(0.0);

    const gpr::Observation obs_train = makeTwoPointObservation(data.x, data.y);
    data.model.optimize(obs_train);
    ASSERT_TRUE(data.model.hasBeenOptimized());
    ASSERT_FALSE(data.model.failedOptim());

    gpr::Observation obs_next = obs_train;
    obs_next.E(0, 0) += 0.05;
    data.model.optimize(obs_next);
    EXPECT_FALSE(data.model.failedOptim());
    EXPECT_FALSE(data.model.lastScgHitIterationBudgetForTesting());
}

TEST_F(SCGTest, UncertainModeRefitUsesFullIterationBudget)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.model.setScgMaxIterationsForTesting(400);
    data.model.setLaplaceSkipScgThreshold(0.0);
    const gpr::Observation training = makeTwoPointObservation(data.x, data.y);
    data.model.optimize(training);
    ASSERT_FALSE(data.model.failedOptim());

    gpr::Observation updated = training;
    updated.E(0, 0) += 0.05;
    updated.G(0, 0) += 0.001;
    gpr::Observation oracle;
    oracle.R = updated.R.topRows(1);
    oracle.E = updated.E.topRows(1);
    oracle.G = updated.G.topRows(1);
    gpr::Coord mode = gpr::Coord::Zero(1, oracle.R.cols());
    mode(0, 0) = 1.0;
    ASSERT_FALSE(data.model.configureModeRefit(oracle, mode, 1e-8));
    data.model.optimize(updated);
    EXPECT_FALSE(data.model.failedOptim());
    EXPECT_FALSE(data.model.lastScgHitIterationBudgetForTesting());

    updated.E(0, 0) += 0.05;
    data.model.optimize(updated);
    EXPECT_FALSE(data.model.failedOptim());
    EXPECT_FALSE(data.model.lastScgHitIterationBudgetForTesting());
}

TEST_F(SCGTest, identicalFitsInOneProcessAgreeBitwise)
{
    // Two models built from the same data in one process, with the heap
    // layout shifted between them, must reach identical hyperparameters:
    // a fit whose reductions depend on buffer addresses is not reproducible
    // from run to run, and the outer loop amplifies a 1e-6 relative
    // difference into a different acquisition sequence.
    ScgFixtureData first;
    setupScgFixture(first);
    first.model.setScgMaxIterationsForTesting(400);
    first.model.setLaplaceSkipScgThreshold(0.0);
    const gpr::Observation obs_train =
        makeTwoPointObservation(first.x, first.y);
    first.model.optimize(obs_train);
    ASSERT_TRUE(first.model.hasBeenOptimized());
    ASSERT_FALSE(first.model.failedOptim());
    const Eigen::VectorXd theta_first =
        first.model.getSexpAtCovarianceFunction().combineParameters();
    gpr::Observation probe;
    probe.R = obs_train.R.row(0);
    probe.R(0, 0) += 0.05;
    gpr::Observation first_probe = probe;
    first.model.calculatePotentialDispatched(first_probe);

    // Shift subsequent allocations by an odd number of doubles.
    std::vector<double> shift(37, 1.0);
    ScgFixtureData second;
    setupScgFixture(second);
    second.model.setScgMaxIterationsForTesting(400);
    second.model.setLaplaceSkipScgThreshold(0.0);
    second.model.optimize(obs_train);
    ASSERT_TRUE(second.model.hasBeenOptimized());
    ASSERT_FALSE(second.model.failedOptim());
    const Eigen::VectorXd theta_second =
        second.model.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(theta_first.size(), theta_second.size());
    for (Eigen::Index i = 0; i < theta_first.size(); ++i) {
        EXPECT_EQ(theta_first(i), theta_second(i))
            << "hyperparameter " << i
            << " differs between identical fits: " << std::setprecision(17)
            << theta_first(i) << " vs " << theta_second(i);
    }
    gpr::Observation second_probe = probe;
    second.model.calculatePotentialDispatched(second_probe);
    ASSERT_EQ(first_probe.E.size(), second_probe.E.size());
    EXPECT_EQ(first_probe.E(0, 0), second_probe.E(0, 0))
        << std::setprecision(17) << first_probe.E(0, 0) << " vs "
        << second_probe.E(0, 0);
    EXPECT_EQ(shift.size(), 37u);
}

TEST_F(SCGTest, exactCurvatureMatchesDirectionalFiniteDifference)
{
    ScgFixtureData data;
    setupScgFixture(data);

    Eigen::VectorXd grad0(data.w.size());
    double energy0 = 0.0;
    gpr::EnergyAndGradient eg0(energy0, grad0);
    data.model.evaluateEnergyAndGradient(data.w, data.x, data.x_ind, data.y,
                                         eg0);

    Eigen::VectorXd direction = -grad0;
    ASSERT_GT(direction.norm(), 0.0);

    double exact_curvature = 0.0;
    ASSERT_TRUE(data.model.evaluateDirectionalCurvature(
        data.x_ind, data.x, data.y, direction, exact_curvature));
    ASSERT_TRUE(std::isfinite(exact_curvature));

    const double sigma = 1e-4 / std::sqrt(direction.dot(direction));
    Eigen::VectorXd w_plus = data.w + sigma * direction;
    Eigen::VectorXd w_minus = data.w - sigma * direction;
    Eigen::VectorXd grad_plus(data.w.size());
    Eigen::VectorXd grad_minus(data.w.size());
    double energy_plus = 0.0;
    double energy_minus = 0.0;
    gpr::EnergyAndGradient eg_plus(energy_plus, grad_plus);
    gpr::EnergyAndGradient eg_minus(energy_minus, grad_minus);
    data.model.evaluateEnergyAndGradient(w_plus, data.x, data.x_ind, data.y,
                                         eg_plus);
    data.model.evaluateEnergyAndGradient(w_minus, data.x, data.x_ind, data.y,
                                         eg_minus);

    const double fd_curvature =
        direction.dot(grad_plus - grad_minus) / (2.0 * sigma);
    const double scale =
        std::max({1.0, std::fabs(exact_curvature), std::fabs(fd_curvature)});

    EXPECT_NEAR(exact_curvature, fd_curvature, 1e-4 * scale);
}

TEST_F(SCGTest, exactCurvatureIncludesPriorsAndTailLowerBarrier)
{
    BarrierCurvatureProbe holder;
    Eigen::VectorXd w(2);
    w << 0.0, 0.1;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 1;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;
    settings.lambda = 10.0;
    settings.curvature_mode = gpr::ScgCurvatureMode::EXACT;
    settings.use_tail_lower_barrier = true;
    settings.tail_lower_barrier = 0.0;

    const double barrier_strength = 0.25;
    const double bayes_prior_weight = std::min(barrier_strength, 0.5);
    const double half_cauchy_A_sq = 2.0;
    const double sigma_m_sq = std::exp(w(0));
    const double half_cauchy_grad =
        bayes_prior_weight *
        (sigma_m_sq / (half_cauchy_A_sq + sigma_m_sq) - 0.5);
    const double half_cauchy_curv =
        bayes_prior_weight * half_cauchy_A_sq * sigma_m_sq /
        ((half_cauchy_A_sq + sigma_m_sq) * (half_cauchy_A_sq + sigma_m_sq));

    const double ell_sq = std::exp(2.0 * w(1));
    const double student_grad =
        bayes_prior_weight * (5.0 * ell_sq / (4.0 + ell_sq) - 1.0);
    const double student_curv =
        bayes_prior_weight * 40.0 * ell_sq / ((4.0 + ell_sq) * (4.0 + ell_sq));

    const double gap1 = w(1) - settings.tail_lower_barrier;
    const double r0 = half_cauchy_grad;
    const double r1 = student_grad - barrier_strength / gap1;
    const double p0 = -r0;
    const double p1 = -r1;
    const double kappa = p0 * p0 + p1 * p1;
    const double gamma = half_cauchy_curv * p0 * p0 + student_curv * p1 * p1 +
                         barrier_strength * p1 * p1 / (gap1 * gap1);
    const double alpha = kappa / (gamma + settings.lambda * kappa);
    const Eigen::Vector2d expected(w(0) + alpha * p0, w(1) + alpha * p1);

    scg.setAlgorithmSettings(settings);
    scg.optimize(x, x_ind, y, w,
                 &BarrierCurvatureProbe::evaluateEnergyAndGradient, holder,
                 barrier_strength);

    EXPECT_NEAR(w(0), expected(0), 1e-12);
    EXPECT_NEAR(w(1), expected(1), 1e-12);
}

TEST_F(SCGTest, finiteDifferenceCurvatureRetriesNonFiniteProbeEnergy)
{
    NonFiniteProbeEnergyHolder holder;
    Eigen::VectorXd w(1);
    w << 0.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 1;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;
    settings.lambda = 10.0;
    settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;

    scg.setAlgorithmSettings(settings);
    scg.optimize(x, x_ind, y, w,
                 &NonFiniteProbeEnergyHolder::evaluateEnergyAndGradient, holder,
                 /*current barrier strength*/ 0.0);

    EXPECT_TRUE(holder.saw_retried_probe)
        << "SCG accepted a finite-difference curvature probe whose objective "
           "energy was non-finite.";
}

TEST_F(SCGTest, mapLbfgsOptimizerReusesMapObjectiveAndReducesFixtureEnergy)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.settings.common.max_iter = 80;
    data.settings.common.tolerance_func = 1.0e-8;
    data.settings.common.tolerance_sol = 1.0e-8;

    Eigen::VectorXd initial_grad(data.w.size());
    double initial_energy = 0.0;
    gpr::EnergyAndGradient initial_eg(initial_energy, initial_grad);
    data.model.evaluateEnergyAndGradient(data.w, data.x, data.x_ind, data.y,
                                         initial_eg);
    ASSERT_TRUE(std::isfinite(initial_energy));

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(data.settings);
    map_lbfgs.optimize(
        data.x, data.x_ind, data.y, data.w,
        &gpr::GaussianProcessRegression::evaluateEnergyAndGradient, data.model,
        /*current barrier strength*/ 0.25);

    Eigen::VectorXd final_grad(data.w.size());
    double final_energy = 0.0;
    gpr::EnergyAndGradient final_eg(final_energy, final_grad);
    data.model.evaluateEnergyAndGradient(data.w, data.x, data.x_ind, data.y,
                                         final_eg);
    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_TRUE(std::isfinite(final_energy));
    EXPECT_LT(final_energy, initial_energy);
    EXPECT_LT(final_grad.norm(), initial_grad.norm());
}

TEST_F(SCGTest, mapLbfgsSufficientDecreaseUsesMachineScaleAllowance)
{
    const double reference = 190.0;
    const double linear_term = -1.0e-8;
    const double rhs = reference + linear_term;
    const double allowance = funcmin::detail::sufficientDecreaseTolerance(
        rhs, reference, linear_term);

    EXPECT_GT(allowance, 0.0);
    EXPECT_TRUE(funcmin::detail::satisfiesSufficientDecrease(
        rhs + 0.5 * allowance, reference, linear_term));
    EXPECT_FALSE(funcmin::detail::satisfiesSufficientDecrease(
        rhs + 4.0 * allowance, reference, linear_term));
    EXPECT_FALSE(funcmin::detail::satisfiesSufficientDecrease(
        std::numeric_limits<double>::infinity(), reference, linear_term));
}

TEST_F(SCGTest, mapLbfgsLineSearchUsesObjectiveValueAfterFirstRejectedTrial)
{
    LineSearchObjectiveValueHolder holder;
    Eigen::VectorXd w(1);
    w << 0.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 2;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(
        x, x_ind, y, w,
        &LineSearchObjectiveValueHolder::evaluateEnergyAndGradient, holder,
        /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.objective_value_calls, 2);
    EXPECT_EQ(holder.energy_gradient_calls, 3);
    EXPECT_NEAR(w(0), 0.25, 1.0e-12);
}

TEST_F(SCGTest, mapLbfgsReusesAcceptedEnergyProbeForGradient)
{
    LineSearchGradientAfterEnergyHolder holder;
    Eigen::VectorXd w(1);
    w << 0.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 2;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(
        x, x_ind, y, w,
        &LineSearchGradientAfterEnergyHolder::evaluateEnergyAndGradient, holder,
        /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.objective_value_calls, 3);
    EXPECT_EQ(holder.energy_gradient_calls, 1);
    EXPECT_EQ(holder.gradient_after_energy_calls, 1);
    EXPECT_NEAR(w(0), 0.25, 1.0e-12);
}

TEST_F(SCGTest, mapLbfgsSeedsLineSearchFromDirectionalCurvature)
{
    CurvatureSeededLineSearchHolder holder;
    Eigen::VectorXd w(1);
    w << 0.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 1;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(
        x, x_ind, y, w,
        &CurvatureSeededLineSearchHolder::evaluateEnergyAndGradient, holder,
        /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.curvature_calls, 1);
    EXPECT_EQ(holder.objective_value_calls, 0);
    EXPECT_EQ(holder.energy_gradient_calls, 2);
    EXPECT_NEAR(w(0), 1.0, 1.0e-12);
}

TEST_F(SCGTest, mapLbfgsAcceptsStationaryWarmStartWithoutLineSearch)
{
    StationaryInitialMapHolder holder;
    Eigen::VectorXd w(1);
    w << 0.5;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 4;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(x, x_ind, y, w,
                       &StationaryInitialMapHolder::evaluateEnergyAndGradient,
                       holder,
                       /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.energy_gradient_calls, 1);
    EXPECT_EQ(holder.objective_value_calls, 0);
    EXPECT_EQ(holder.curvature_calls, 0);
    EXPECT_NEAR(w(0), 0.5, 1.0e-12);
}

TEST_F(SCGTest, mapLbfgsStationarityIgnoresObjectiveOffset)
{
    const Eigen::VectorXd empty = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);
    for (const double offset: {0.0, 0x1p26, -0x1p26}) {
        SCOPED_TRACE(offset);
        OffsetQuadraticHolder holder;
        holder.offset = offset;
        Eigen::VectorXd w = Eigen::VectorXd::Constant(1, 0.25);
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = 0;
        settings.common.report_level = 0;
        settings.common.tolerance_func = 0.0;
        settings.common.tolerance_sol = 0.0;
        funcmin::MapLBFGS optimizer;
        optimizer.setAlgorithmSettings(settings);
        optimizer.optimize(x, empty, empty, w,
                           &OffsetQuadraticHolder::evaluateEnergyAndGradient,
                           holder, 0.0);
        EXPECT_FALSE(optimizer.failedOptim);
        EXPECT_NEAR(w(0), 0.0, 1.0e-12);
    }
}

TEST_F(SCGTest, mapLbfgsFunctionConvergenceIgnoresObjectiveOffset)
{
    const Eigen::VectorXd empty = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);
    for (const double offset: {0.0, 0x1p16, -0x1p16}) {
        SCOPED_TRACE(offset);
        OffsetQuadraticHolder holder;
        holder.offset = offset;
        holder.curvature = 0.5;
        Eigen::VectorXd w = Eigen::VectorXd::Constant(1, 0.5);
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = 0;
        settings.common.report_level = 0;
        settings.common.tolerance_func = 1.0e-4;
        settings.common.tolerance_sol = 0.0;
        funcmin::MapLBFGS optimizer;
        optimizer.setAlgorithmSettings(settings);
        optimizer.optimize(x, empty, empty, w,
                           &OffsetQuadraticHolder::evaluateEnergyAndGradient,
                           holder, 0.0);
        EXPECT_FALSE(optimizer.failedOptim);
        EXPECT_NEAR(w(0), 0.0, 1.0e-12);
    }
}

TEST_F(SCGTest, mapLbfgsArmijoRejectsResolvedIncreaseAboveLargeOffset)
{
    for (const double offset: {0.0, 0x1p26, -0x1p26}) {
        SCOPED_TRACE(offset);
        EXPECT_FALSE(funcmin::detail::satisfiesSufficientDecrease(
            offset + 0.25, offset, -0.125));
        EXPECT_TRUE(funcmin::detail::satisfiesSufficientDecrease(
            offset - 0.25, offset, -0.125));
    }
}

TEST_F(SCGTest, scgFunctionConvergenceIgnoresObjectiveOffset)
{
    const Eigen::VectorXd empty = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);
    for (const double offset: {0.0, 0x1p16, -0x1p16}) {
        SCOPED_TRACE(offset);
        OffsetQuadraticHolder holder;
        holder.offset = offset;
        holder.curvature = 0.5;
        Eigen::VectorXd w = Eigen::VectorXd::Constant(1, 0.5);
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = 0;
        settings.common.report_level = 0;
        settings.common.tolerance_func = 1.0e-8;
        settings.common.tolerance_sol = 1.0e-2;
        settings.curvature_mode = gpr::ScgCurvatureMode::EXACT;
        settings.lambda = 100.0;
        scg.setAlgorithmSettings(settings);
        scg.optimize(x, empty, empty, w,
                     &OffsetQuadraticHolder::evaluateEnergyAndGradient, holder,
                     0.0);
        EXPECT_FALSE(scg.failedOptim);
        EXPECT_LT(std::fabs(w(0)), 1.0e-4);
    }
}

// A zero-spread (degenerate) energy target must not anchor the magnSigma2
// ceiling to an absolute constant. Before the scale-free fix,
// mapMaxLogMagnSigma2 floored at log(2.0) unconditionally, so a warm start
// like w(0)=10 (far above log(2)~0.693) hit a hard barrier violation
// (addLogBarrierPenalty always fails outside the interior, regardless of
// barrier_strength) and MAP-LBFGS failed on the very first evaluation. The
// fix gates the ceiling on have_signal_variance (y actually carries spread);
// with degenerate y the ceiling is inactive, so this stationary base
// objective (zero gradient, energy=1.0, same fixture as
// mapLbfgsAcceptsStationaryWarmStartWithoutLineSearch) converges immediately
// instead of failing.
TEST_F(SCGTest, mapLbfgsDegenerateSignalVarianceDisablesCeiling)
{
    StationaryInitialMapHolder holder;
    Eigen::VectorXd w(1);
    w << 10.0;
    const Eigen::VectorXd y = (Eigen::Vector2d() << 1.0, 1.0).finished();
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 4;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(x, x_ind, y, w,
                       &StationaryInitialMapHolder::evaluateEnergyAndGradient,
                       holder,
                       /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.energy_gradient_calls, 1);
    EXPECT_NEAR(w(0), 10.0, 1.0e-12);
}

TEST_F(SCGTest, mapLbfgsTreatsPositiveLogBarrierGapAsInterior)
{
    BarrierInteriorMapHolder holder;
    const Eigen::VectorXd y = (Eigen::Vector2d() << 0.0, 2.0).finished();
    const double y_mean = y.mean();
    const double y_var = (y.array() - y_mean).square().mean();
    const double max_log_magnSigma2 =
        std::max(std::log(2.0), std::log(100.0 * y_var));

    Eigen::VectorXd w(1);
    w << std::nextafter(max_log_magnSigma2,
                        -std::numeric_limits<double>::infinity());
    ASSERT_GT(max_log_magnSigma2 - w(0), 0.0);
    ASSERT_LT(max_log_magnSigma2 - w(0),
              std::sqrt(std::numeric_limits<double>::epsilon()));

    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 4;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(x, x_ind, y, w,
                       &BarrierInteriorMapHolder::evaluateEnergyAndGradient,
                       holder, holder.barrier_strength);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.energy_gradient_calls, 1);
    EXPECT_NEAR(w(0),
                std::nextafter(max_log_magnSigma2,
                               -std::numeric_limits<double>::infinity()),
                0.0);
}

TEST_F(SCGTest, mapLbfgsLineSearchKeepsFirstTrialFullGradient)
{
    FirstTrialAcceptedObjectiveValueHolder holder;
    Eigen::VectorXd w(1);
    w << 0.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 2;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(
        x, x_ind, y, w,
        &FirstTrialAcceptedObjectiveValueHolder::evaluateEnergyAndGradient,
        holder,
        /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.objective_value_calls, 0);
    EXPECT_EQ(holder.energy_gradient_calls, 2);
    EXPECT_NEAR(w(0), 0.5, 1.0e-12);
}

TEST_F(SCGTest, mapLbfgsFirstTrialUsesObjectiveValueWhenGradientHookExists)
{
    FirstTrialAcceptedGradientAfterEnergyHolder holder;
    Eigen::VectorXd w(1);
    w << 0.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 2;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(
        x, x_ind, y, w,
        &FirstTrialAcceptedGradientAfterEnergyHolder::evaluateEnergyAndGradient,
        holder, /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.objective_value_calls, 1);
    EXPECT_EQ(holder.energy_gradient_calls, 1);
    EXPECT_EQ(holder.gradient_after_energy_calls, 1);
    EXPECT_NEAR(w(0), 0.5, 1.0e-12);
}

TEST_F(SCGTest, mapLbfgsLineSearchAcceptsNonmonotoneRecentReference)
{
    NonmonotoneLineSearchHolder holder;
    Eigen::VectorXd w(1);
    w << 0.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 2;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(x, x_ind, y, w,
                       &NonmonotoneLineSearchHolder::evaluateEnergyAndGradient,
                       holder,
                       /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.objective_value_calls, 0);
    EXPECT_EQ(holder.energy_gradient_calls, 3);
    EXPECT_NEAR(w(0), 2.0, 1.0e-12);
}

TEST_F(SCGTest,
       mapLbfgsLineSearchFallsBackToEnergyGradientWithoutObjectiveValue)
{
    LineSearchNoObjectiveValueHolder holder;
    Eigen::VectorXd w(1);
    w << 0.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 1;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(
        x, x_ind, y, w,
        &LineSearchNoObjectiveValueHolder::evaluateEnergyAndGradient, holder,
        /*current barrier strength*/ 0.0);

    EXPECT_FALSE(map_lbfgs.failedOptim);
    EXPECT_EQ(holder.energy_gradient_calls, 2);
    EXPECT_NEAR(w(0), 0.5, 1.0e-12);
}

TEST_F(SCGTest, mapLbfgsCachesBbInverseHessianApproximation)
{
    OneDimensionalQuadraticHolder holder;
    Eigen::VectorXd w(1);
    w << 3.0;
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(0);
    const Eigen::VectorXd x_ind = Eigen::VectorXd::Zero(0);
    const gpr::EigenMatrix x(0, 0);

    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 4;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 0.0;
    settings.common.tolerance_sol = 0.0;

    funcmin::MapLBFGS map_lbfgs;
    map_lbfgs.setAlgorithmSettings(settings);
    map_lbfgs.optimize(
        x, x_ind, y, w,
        &OneDimensionalQuadraticHolder::evaluateEnergyAndGradient, holder,
        /*current barrier strength*/ 0.0);

    ASSERT_FALSE(map_lbfgs.failedOptim);
    ASSERT_TRUE(map_lbfgs.hasInverseHessianApproximation());
    ASSERT_EQ(map_lbfgs.inverseHessianApproximation().rows(), 1);
    ASSERT_EQ(map_lbfgs.inverseHessianApproximation().cols(), 1);
    EXPECT_NEAR(map_lbfgs.inverseHessianApproximation()(0, 0), 0.25, 1.0e-12);

    Eigen::VectorXd gradient(1);
    gradient << 4.0;
    const Eigen::VectorXd predicted_shift =
        map_lbfgs.applyInverseHessianApproximation(gradient);
    ASSERT_EQ(predicted_shift.size(), 1);
    EXPECT_NEAR(predicted_shift(0), 1.0, 1.0e-12);
}

TEST_F(SCGTest, setParametersAppliesTrailingLaplaceNoise)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd theta_cov =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    const double noise = 2.5e-6;
    Eigen::VectorXd theta(theta_cov.size() + 1);
    theta.head(theta_cov.size()) = theta_cov;
    theta(theta.size() - 1) = std::log(noise);

    Eigen::VectorXd gradient(theta.size());
    double energy = 0.0;
    gpr::EnergyAndGradient eg(energy, gradient);
    data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind, data.y, eg);

    ASSERT_TRUE(std::isfinite(energy));
    EXPECT_NEAR(data.model.getLikGaussian().getSigma2(), noise,
                10.0 * std::numeric_limits<double>::epsilon());
}

TEST_F(SCGTest, packInlaHyperparametersPreservesTrailingLaplaceNoise)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd theta_cov =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    const double noise = 2.5e-6;
    Eigen::VectorXd theta(theta_cov.size() + 1);
    theta.head(theta_cov.size()) = theta_cov;
    theta(theta.size() - 1) = std::log(noise);

    data.model.setParameters(theta);

    const Eigen::VectorXd packed = data.model.packInlaHyperparameters();
    ASSERT_EQ(packed.size(), theta.size());
    EXPECT_TRUE(packed.head(theta_cov.size()).isApprox(theta_cov));
    EXPECT_DOUBLE_EQ(packed(packed.size() - 1), std::log(noise));
}

TEST_F(SCGTest, trailingLaplaceNoiseGradientMatchesFiniteDifference)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd theta_cov =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    Eigen::VectorXd theta(theta_cov.size() + 1);
    theta.head(theta_cov.size()) = theta_cov;
    theta(theta.size() - 1) = std::log(2.5e-6);

    Eigen::VectorXd gradient(theta.size());
    double energy = 0.0;
    gpr::EnergyAndGradient eg(energy, gradient);
    data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind, data.y, eg);

    ASSERT_TRUE(std::isfinite(eg.energy));
    ASSERT_EQ(eg.gradient.size(), theta.size());
    ASSERT_TRUE(eg.gradient.allFinite());

    const double h = 1.0e-4;
    Eigen::VectorXd theta_plus = theta;
    Eigen::VectorXd theta_minus = theta;
    theta_plus(theta.size() - 1) += h;
    theta_minus(theta.size() - 1) -= h;

    Eigen::VectorXd g_dummy(theta.size());
    double e_plus = 0.0;
    double e_minus = 0.0;
    gpr::EnergyAndGradient eg_plus(e_plus, g_dummy);
    gpr::EnergyAndGradient eg_minus(e_minus, g_dummy);
    data.model.evaluateEnergyAndGradient(theta_plus, data.x, data.x_ind, data.y,
                                         eg_plus);
    data.model.evaluateEnergyAndGradient(theta_minus, data.x, data.x_ind,
                                         data.y, eg_minus);
    ASSERT_TRUE(std::isfinite(eg_plus.energy));
    ASSERT_TRUE(std::isfinite(eg_minus.energy));

    const double fd = (eg_plus.energy - eg_minus.energy) / (2.0 * h);
    const double scale = std::max(
        {1.0, std::fabs(fd), std::fabs(eg.gradient(theta.size() - 1))});
    EXPECT_NEAR(eg.gradient(theta.size() - 1), fd, 1.0e-4 * scale);
}

TEST_F(SCGTest, trailingLaplaceNoiseHessianMatchesGradientFiniteDifference)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd theta_cov =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    Eigen::VectorXd theta(theta_cov.size() + 1);
    theta.head(theta_cov.size()) = theta_cov;
    theta(theta.size() - 1) = std::log(2.5e-6);

    Eigen::VectorXd grad0(theta.size());
    double energy0 = 0.0;
    gpr::EnergyAndGradient eg0(energy0, grad0);
    data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind, data.y,
                                         eg0);
    ASSERT_TRUE(std::isfinite(eg0.energy));
    ASSERT_EQ(eg0.gradient.size(), theta.size());

    Eigen::MatrixXd H;
    ASSERT_TRUE(data.model.assembleExactHessian(
        data.x_ind, data.x, data.y, static_cast<int>(theta.size()), H));
    ASSERT_EQ(H.rows(), theta.size());
    ASSERT_EQ(H.cols(), theta.size());
    ASSERT_TRUE(H.allFinite());

    const double h = 1.0e-4;
    Eigen::VectorXd theta_plus = theta;
    Eigen::VectorXd theta_minus = theta;
    theta_plus(theta.size() - 1) += h;
    theta_minus(theta.size() - 1) -= h;

    auto grad_at = [&](const Eigen::VectorXd& w) {
        Eigen::VectorXd g(w.size());
        double e = 0.0;
        gpr::EnergyAndGradient eg(e, g);
        data.model.evaluateEnergyAndGradient(w, data.x, data.x_ind, data.y, eg);
        return eg.gradient;
    };

    const Eigen::VectorXd h_col_fd =
        (grad_at(theta_plus) - grad_at(theta_minus)) / (2.0 * h);
    ASSERT_EQ(h_col_fd.size(), theta.size());
    ASSERT_TRUE(h_col_fd.allFinite());

    const int noise_col = static_cast<int>(theta.size() - 1);
    const double scale = std::max({1.0, H.col(noise_col).cwiseAbs().maxCoeff(),
                                   h_col_fd.cwiseAbs().maxCoeff()});
    for (int i = 0; i < H.rows(); ++i) {
        EXPECT_NEAR(H(i, noise_col), h_col_fd(i), 2.0e-3 * scale)
            << "noise Hessian column mismatch at row " << i;
    }
}

TEST_F(SCGTest, assembleExactHessianMatchesFiniteDifferenceOfGradient)
{
    // Feeds the polarisation identity test
    // (test_polarisation_identity_recovers_off_diagonal in
    // python/tests/test_sympy_laplace.py) through the C++ implementation and
    // cross-checks against a central-difference of the gradient.
    ScgFixtureData data;
    setupScgFixture(data);

    const int p = static_cast<int>(data.w.size());

    // Make sure evaluateEnergyAndGradient has populated the cached Cholesky
    // factor + alpha that the directional oracle relies on.
    Eigen::VectorXd grad0(p);
    double energy0 = 0.0;
    gpr::EnergyAndGradient eg0(energy0, grad0);
    data.model.evaluateEnergyAndGradient(data.w, data.x, data.x_ind, data.y,
                                         eg0);

    Eigen::MatrixXd H;
    ASSERT_TRUE(
        data.model.assembleExactHessian(data.x_ind, data.x, data.y, p, H));
    ASSERT_EQ(H.rows(), p);
    ASSERT_EQ(H.cols(), p);
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            ASSERT_TRUE(std::isfinite(H(i, j)));
        }
    }

    // Symmetry is enforced by construction (H(j,i) = H(i,j)), but check the
    // diagonal consistency between the two probes that touch it.
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            EXPECT_DOUBLE_EQ(H(i, j), H(j, i));
        }
    }

    // Central difference of the gradient along each axis -- one column of H
    // per FD call. 1e-3 relative step is a reasonable compromise for the test
    // fixture's hyperparameter scale.
    auto grad_at = [&](const Eigen::VectorXd& w) {
        Eigen::VectorXd g(w.size());
        double e = 0.0;
        gpr::EnergyAndGradient eg(e, g);
        data.model.evaluateEnergyAndGradient(w, data.x, data.x_ind, data.y, eg);
        return g;
    };

    Eigen::MatrixXd H_fd(p, p);
    for (int j = 0; j < p; ++j) {
        const double h = 1e-3 * std::max(1.0, std::fabs(data.w(j)));
        Eigen::VectorXd w_plus = data.w;
        Eigen::VectorXd w_minus = data.w;
        w_plus(j) += h;
        w_minus(j) -= h;
        Eigen::VectorXd g_plus = grad_at(w_plus);
        Eigen::VectorXd g_minus = grad_at(w_minus);
        H_fd.col(j) = (g_plus - g_minus) / (2.0 * h);
    }
    // Symmetrise the FD Hessian (the true Hessian is symmetric; any
    // asymmetry in H_fd is O(h^2) truncation noise).
    H_fd = 0.5 * (H_fd + H_fd.transpose().eval());

    const double scale =
        std::max({1.0, H.cwiseAbs().maxCoeff(), H_fd.cwiseAbs().maxCoeff()});
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            EXPECT_NEAR(H(i, j), H_fd(i, j), 1e-3 * scale)
                << "H(" << i << "," << j << ") mismatch: "
                << "analytic=" << H(i, j) << " fd=" << H_fd(i, j);
        }
    }
}

TEST_F(SCGTest, ObjectiveStationarityReadsTheFittedObjectiveUnderLoo)
{
    // The refit-skip test must read the gradient of the objective the
    // hyperparameters were fitted on. Under the leave-one-out objective the
    // marginal-likelihood gradient is not small at the LOO optimum, which
    // made every outer iteration refit; the dispatcher returns the LOO
    // gradient there and the marginal-likelihood gradient otherwise.
    ScgFixtureData data;
    setupScgFixture(data);
    const Eigen::VectorXd theta = data.w;
    data.model.setUseTrainingGeometryHandle(true);

    Eigen::VectorXd g_nlml(theta.size());
    double e_nlml = 0.0;
    gpr::EnergyAndGradient eg_nlml(e_nlml, g_nlml);
    data.model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::NLML);
    data.model.evaluateHyperparameterObjectiveEnergyAndGradient(
        theta, data.x, data.x_ind, data.y, eg_nlml);
    Eigen::VectorXd g_ref(theta.size());
    double e_ref = 0.0;
    gpr::EnergyAndGradient eg_ref(e_ref, g_ref);
    data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind, data.y,
                                         eg_ref);
    ASSERT_TRUE(g_nlml.allFinite());
    EXPECT_NEAR((g_nlml - g_ref).norm(), 0.0, 1e-12 * (1.0 + g_ref.norm()));

    data.model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::LOO);
    Eigen::VectorXd g_loo(theta.size());
    double e_loo = 0.0;
    gpr::EnergyAndGradient eg_loo(e_loo, g_loo);
    data.model.evaluateHyperparameterObjectiveEnergyAndGradient(
        theta, data.x, data.x_ind, data.y, eg_loo);
    gpr::TrainingKernelGeometry geometry;
    ASSERT_TRUE(
        data.model.prepareTrainingKernelGeometry(data.x, data.x_ind, geometry));
    Eigen::VectorXd g_loo_ref(theta.size());
    double e_loo_ref = 0.0;
    gpr::EnergyAndGradient eg_loo_ref(e_loo_ref, g_loo_ref);
    data.model.evaluateLeaveOneOutEnergyAndGradientFromGeometry(
        theta, geometry, data.x, data.x_ind, data.y, eg_loo_ref);
    ASSERT_TRUE(g_loo.allFinite());
    EXPECT_NEAR(e_loo, e_loo_ref, 1e-12 * (1.0 + std::abs(e_loo_ref)));
    EXPECT_NEAR((g_loo - g_loo_ref).norm(), 0.0,
                1e-12 * (1.0 + g_loo_ref.norm()));
    // And it is a different objective: the two gradients disagree.
    EXPECT_GT((g_loo - g_nlml).norm(), 1e-6 * (1.0 + g_nlml.norm()));
    data.model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::NLML);
}

TEST_F(SCGTest, ObjectiveStationaritySliceHessianUsesPredictedMapShiftNorm)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd theta = data.w;
    Eigen::VectorXd gradient(theta.size());
    double energy = 0.0;
    gpr::EnergyAndGradient eg(energy, gradient);
    data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind, data.y, eg);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), theta.size());
    ASSERT_TRUE(gradient.allFinite());

    Eigen::MatrixXd U(theta.size(), theta.size());
    U << 2.0, 0.7, -0.2, 0.0, 1.5, 0.4, 0.0, 0.0, 1.1;
    const Eigen::VectorXd decrement =
        U.transpose().triangularView<Eigen::Lower>().solve(gradient);
    const Eigen::VectorXd expected_shift =
        U.triangularView<Eigen::Upper>().solve(decrement);
    const double expected_norm = expected_shift.norm();

    data.model.setObjectiveStationarityHessianCholForTesting(U);
    const double map_norm = data.model.computeObjectiveStationarityShiftNorm(
        data.x, data.x_ind, data.y, theta);
    EXPECT_NEAR(map_norm, expected_norm, expected_norm * 1.0e-12);

    data.model.setObjectiveStationarityHessianCholForTesting(2.0 * U);
    data.model.setSliceLaplaceHessianCholForTesting(U);
    const double slice_norm = data.model.computeObjectiveStationarityShiftNorm(
        data.x, data.x_ind, data.y, theta);
    EXPECT_NEAR(slice_norm, expected_norm, expected_norm * 1.0e-12);
}

TEST_F(SCGTest, ObjectiveStationarityUsesCachedInverseHessianApproximation)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd theta = data.w;
    Eigen::VectorXd gradient(theta.size());
    double energy = 0.0;
    gpr::EnergyAndGradient eg(energy, gradient);
    data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind, data.y, eg);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), theta.size());
    ASSERT_TRUE(gradient.allFinite());

    Eigen::MatrixXd H_inverse(theta.size(), theta.size());
    H_inverse << 0.8, 0.1, -0.05, 0.1, 0.6, 0.02, -0.05, 0.02, 0.4;
    const double expected_norm = (H_inverse * gradient).norm();

    data.model.setObjectiveStationarityInverseHessianForTesting(H_inverse);
    const double map_norm = data.model.computeObjectiveStationarityShiftNorm(
        data.x, data.x_ind, data.y, theta);
    EXPECT_NEAR(map_norm, expected_norm, expected_norm * 1.0e-12);
}

TEST_F(SCGTest, ObjectiveStationarityRefreshUsesNoNormConditionedObjectiveFrame)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.model.setDisableOutputNormalization(true);

    const Eigen::VectorXd raw_theta =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    const double raw_noise = data.model.getLikGaussian().getSigma2();
    const double raw_const =
        data.model.getConstantCovarianceFunction().getConstSigma2();

    Eigen::VectorXd conditioned_y = data.y;
    const double target_scale =
        std::sqrt(conditioned_y.squaredNorm() /
                  static_cast<double>(conditioned_y.size()));
    ASSERT_TRUE(std::isfinite(target_scale));
    ASSERT_GT(target_scale, 0.0);
    conditioned_y /= target_scale;

    Eigen::VectorXd conditioned_theta = raw_theta;
    conditioned_theta(0) -= 2.0 * std::log(target_scale);

    ScgFixtureData expected_data;
    setupScgFixture(expected_data);
    expected_data.model.setDisableOutputNormalization(true);
    const double inv_c2 = 1.0 / (target_scale * target_scale);
    expected_data.model.getLikGaussian().setSigma2(raw_noise * inv_c2);
    expected_data.model.getConstantCovarianceFunction().setConstSigma2(
        raw_const * inv_c2);

    Eigen::VectorXd expected_gradient(raw_theta.size());
    double expected_energy = 0.0;
    gpr::EnergyAndGradient expected_eg(expected_energy, expected_gradient);
    expected_data.model.evaluateEnergyAndGradient(
        conditioned_theta, data.x, data.x_ind, conditioned_y, expected_eg);
    ASSERT_TRUE(std::isfinite(expected_energy));
    ASSERT_EQ(expected_gradient.size(), raw_theta.size());
    ASSERT_TRUE(expected_gradient.allFinite());

    data.model.setObjectiveStationarityInverseHessianForTesting(
        Eigen::MatrixXd::Identity(raw_theta.size(), raw_theta.size()));
    data.model.setObjectiveStationaritySkipThreshold(
        std::numeric_limits<double>::max());

    double shift_norm = std::numeric_limits<double>::infinity();
    ASSERT_TRUE(data.model.refreshFullDataPosteriorIfObjectiveStationary(
        makeTwoPointObservation(data.x, data.y), &shift_norm));
    ASSERT_TRUE(std::isfinite(shift_norm));
    EXPECT_NEAR(shift_norm, expected_gradient.norm(),
                std::max(1.0, expected_gradient.norm()) * 1.0e-12);

    const Eigen::VectorXd restored_theta =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(restored_theta.size(), raw_theta.size());
    EXPECT_TRUE(restored_theta.isApprox(
        raw_theta, 10.0 * std::numeric_limits<double>::epsilon()));
    EXPECT_NEAR(data.model.getLikGaussian().getSigma2(), raw_noise,
                10.0 * std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(data.model.getConstantCovarianceFunction().getConstSigma2(),
                raw_const, 10.0 * std::numeric_limits<double>::epsilon());
}

TEST_F(SCGTest, ObjectiveStationarityUsesBbScalarInverseWhenNoHessianExists)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd theta = data.w;
    Eigen::VectorXd gradient(theta.size());
    double energy = 0.0;
    gpr::EnergyAndGradient eg(energy, gradient);
    data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind, data.y, eg);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), theta.size());
    ASSERT_TRUE(gradient.allFinite());

    constexpr double bb_inverse_scale = 0.25;
    data.model.setObjectiveStationarityBbInverseScaleForTesting(
        theta.size(), bb_inverse_scale);
    const double map_norm = data.model.computeObjectiveStationarityShiftNorm(
        data.x, data.x_ind, data.y, theta);
    EXPECT_NEAR(map_norm, bb_inverse_scale * gradient.norm(),
                std::max(1.0, gradient.norm()) * 1.0e-12);
}

TEST_F(SCGTest, ObjectiveStationarityAutoThresholdUsesOptimizerStepScale)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd theta = data.w;
    EXPECT_FALSE(data.model.getObjectiveStationaritySkipAuto());
    data.model.setObjectiveStationaritySkipAuto(true);

    const double expected_threshold =
        data.settings.common.tolerance_sol * (1.0 + theta.norm());
    const double auto_threshold =
        data.model.objectiveStationaritySkipThresholdForTesting(theta);
    EXPECT_NEAR(auto_threshold, expected_threshold,
                expected_threshold * 1.0e-12);

    Eigen::VectorXd gradient(theta.size());
    double energy = 0.0;
    gpr::EnergyAndGradient eg(energy, gradient);
    data.model.evaluateEnergyAndGradient(theta, data.x, data.x_ind, data.y, eg);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), theta.size());
    ASSERT_TRUE(gradient.allFinite());
    ASSERT_GT(gradient.norm(), 0.0);
    ASSERT_GT(auto_threshold, 0.0);

    const double inverse_scale = (0.5 * auto_threshold) / gradient.norm();
    data.model.setObjectiveStationarityInverseHessianForTesting(
        inverse_scale * Eigen::MatrixXd::Identity(theta.size(), theta.size()));

    double shift_norm = std::numeric_limits<double>::infinity();
    ASSERT_TRUE(data.model.refreshFullDataPosteriorIfObjectiveStationary(
        makeTwoPointObservation(data.x, data.y), &shift_norm));
    EXPECT_LT(shift_norm, auto_threshold);
}

TEST_F(SCGTest, AutomaticStationarityDoesNotBuildDenseHessianAfterScg)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.model.setScgMaxIterationsForTesting(400);
    data.model.setHssvdBackend(true);
    data.model.setHssvdObjectiveContractions(true);
    data.model.setLaplaceSkipScgThreshold(0.0);
    data.model.setObjectiveStationaritySkipAuto(true);
    const gpr::Observation observation =
        makeTwoPointObservation(data.x, data.y);

    data.model.optimize(observation);
    ASSERT_FALSE(data.model.failedOptim());
    EXPECT_FALSE(data.model.hasObjectiveStationarityHessianForTesting());

    ScgFixtureData reference;
    setupScgFixture(reference);
    reference.model.setScgMaxIterationsForTesting(400);
    reference.model.setHssvdBackend(true);
    reference.model.setHssvdObjectiveContractions(true);
    reference.model.setLaplaceSkipScgThreshold(0.0);
    reference.model.optimize(observation);
    ASSERT_FALSE(reference.model.failedOptim());
    const Eigen::VectorXd fitted =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    const Eigen::VectorXd expected =
        reference.model.getSexpAtCovarianceFunction().combineParameters();
    EXPECT_EQ((fitted - expected).norm(), 0.0);
}

TEST_F(SCGTest, ActiveLengthscalesRemainFixedUntilFullRefit)
{
    checkFixedLengthscaleSubspace(scg);
}

TEST_F(SCGTest, ModeRefitsPreservePairIdentityAndRefreshOnUncertainty)
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.positions.resize(1, 9);
    conf.atoms_mov.positions << 0, 0, 0, 1, 0, 0, 4, 0, 0;
    conf.atoms_mov.type.resize(1, 3);
    conf.atoms_mov.type << 0, 1, 2;
    conf.pairtype.resize(3, 3);
    conf.pairtype << EMPTY, 0, 1, 0, EMPTY, 2, 1, 2, EMPTY;
    conf.n_pt = 3;
    const gpr::FieldMatrixd lengths = gpr::FieldMatrixd::Ones(1, 3);
    Eigen::VectorXd mode = Eigen::VectorXd::Zero(9);
    mode(0) = -std::sqrt(0.5);
    mode(3) = std::sqrt(0.5);
    gpr::ModeRefitPolicy policy;
    const std::vector<bool> expected{true, false, false};
    EXPECT_EQ(policy.select(conf.atoms_mov.positions, conf, lengths, mode, 0.01,
                            0.01, 0.05),
              expected);
    EXPECT_EQ(policy.select(conf.atoms_mov.positions, conf, lengths, -mode,
                            0.01, 0.01, 0.05),
              expected);
    EXPECT_TRUE(policy
                    .select(conf.atoms_mov.positions, conf, lengths, mode, 0.1,
                            0.01, 0.05)
                    .empty());
    EXPECT_TRUE(policy
                    .select(conf.atoms_mov.positions, conf, lengths, mode, 0.01,
                            0.1, 0.05)
                    .empty());
    EXPECT_EQ(policy.select(conf.atoms_mov.positions, conf, lengths, mode, 0.01,
                            0.01, 0.05),
              expected);
    Eigen::VectorXd rotated = Eigen::VectorXd::Zero(9);
    rotated(1) = -std::sqrt(0.5);
    rotated(4) = std::sqrt(0.5);
    EXPECT_TRUE(policy
                    .select(conf.atoms_mov.positions, conf, lengths, rotated,
                            0.01, 0.01, 0.05)
                    .empty());
}

TEST_F(SCGTest, ModeRefitsIncludeMovingFrozenPairsAndFullRefreshes)
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.positions = gpr::Coord::Zero(1, 3);
    conf.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 1);
    conf.atoms_froz_active.positions.resize(1, 6);
    conf.atoms_froz_active.positions << 1, 0, 0, 4, 0, 0;
    conf.atoms_froz_active.type.resize(1, 2);
    conf.atoms_froz_active.type << 1, 2;
    conf.pairtype.resize(3, 3);
    conf.pairtype.setConstant(EMPTY);
    conf.pairtype(0, 1) = conf.pairtype(1, 0) = 0;
    conf.pairtype(0, 2) = conf.pairtype(2, 0) = 1;
    conf.n_pt = 2;
    const gpr::FieldMatrixd lengths = gpr::FieldMatrixd::Ones(1, 2);
    const Eigen::Vector3d mode(1, 0, 0);
    gpr::ModeRefitPolicy policy;
    for (int i = 0; i < 7; ++i) {
        EXPECT_EQ(policy.select(conf.atoms_mov.positions, conf, lengths, mode,
                                0.01, 0.01, 0.05),
                  (std::vector<bool>{true, false}));
    }
    EXPECT_TRUE(policy
                    .select(conf.atoms_mov.positions, conf, lengths, mode, 0.01,
                            0.01, 0.05)
                    .empty());
    EXPECT_EQ(policy.select(conf.atoms_mov.positions, conf, lengths, mode, 0.01,
                            0.01, 0.05),
              (std::vector<bool>{true, false}));
    EXPECT_TRUE(policy
                    .select(conf.atoms_mov.positions, conf, lengths,
                            Eigen::Vector3d::Zero(), 0.01, 0.01, 0.05)
                    .empty());
}

TEST_F(SCGTest, MapLbfgsActiveLengthscalesRemainFixedUntilFullRefit)
{
    funcmin::MapLBFGS optimizer;
    checkFixedLengthscaleSubspace(optimizer);
}

TEST_F(SCGTest, NativeSolversRetainTheSuppliedMapObjective)
{
    checkSuppliedMapObjective(scg);
    funcmin::MapLBFGS optimizer;
    checkSuppliedMapObjective(optimizer);
}

#ifdef USE_RGMIN
TEST_F(SCGTest, RgminScgActiveLengthscalesRemainFixedUntilFullRefit)
{
    funcmin::RgminScg optimizer;
    checkFixedLengthscaleSubspace(optimizer);
}

TEST_F(SCGTest, RgminLbfgsActiveLengthscalesRemainFixedUntilFullRefit)
{
    funcmin::RgminOpt optimizer;
    optimizer.setMethod(RGMIN_LBFGS);
    checkFixedLengthscaleSubspace(optimizer);
}

TEST_F(SCGTest, RgminExactNewtonRunsTheRealGpObjective)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.w = data.w_ref + Eigen::VectorXd::Constant(data.w_ref.size(), 1.0e-3);
    data.settings.common.max_iter = 20;
    data.settings.common.report_level = 0;
    data.settings.common.tolerance_func = 1.0e-8;
    data.settings.common.tolerance_sol = 1.0e-8;
    funcmin::RgminOpt optimizer;
    optimizer.setExactNewton(true);
    optimizer.setAlgorithmSettings(data.settings);
    optimizer.optimize(
        data.x, data.x_ind, data.y, data.w,
        &gpr::GaussianProcessRegression::evaluateEnergyAndGradient, data.model,
        0.0);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(optimizer.newtonRoute(),
              funcmin::RgminOpt::NewtonRoute::Completed);
    EXPECT_EQ(optimizer.acceptedSteps(), 2u);
    EXPECT_EQ(optimizer.logicalObjectiveWork(), 6u);
    EXPECT_EQ(optimizer.physicalObjectiveWork(), 6u);
}

TEST_F(SCGTest, ModelOptimizeDispatchesExactNewtonWithAndWithoutGeometryCache)
{
    for (const char* spelling: {"RGMIN_RFO", "rfo", "newton"}) {
        for (const bool cache_geometry: {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << spelling << " cache=" << cache_geometry);
            ScgFixtureData data;
            setupScgFixture(data);
            data.model.getSexpAtCovarianceFunction().setParameters(
                data.w_ref +
                Eigen::VectorXd::Constant(data.w_ref.size(), 1.0e-3));
            data.model.setUseTrainingGeometryHandle(cache_geometry);
            data.model.setHyperparameterOptimizationMode(
                gpr::HyperparameterOptimizationMode::RGMIN_OPT);
            rgmin_method_t method = RGMIN_RFO;
            if (std::string_view(spelling) != "RGMIN_RFO") {
                ASSERT_TRUE(
                    funcmin::RgminOpt::methodFromName(spelling, method));
            }
            ASSERT_EQ(method, RGMIN_RFO);
            data.model.setRgminMethod(method);
            data.model.setScgMaxIterationsForTesting(20);
            data.model.setFitTolerancesForTesting(2.0e-5, 2.0e-5);
            data.model.optimize(makeTwoPointObservation(data.x, data.y));

            EXPECT_EQ(
                data.model.rgminNewtonRouteForTesting(),
                static_cast<int>(funcmin::RgminOpt::NewtonRoute::Completed));
            EXPECT_EQ(data.model.lastFitIterations(), 1);
            EXPECT_EQ(data.model.lastFitEvaluationsForTesting(),
                      cache_geometry ? 2u : 4u);
            ASSERT_EQ(data.model.rgminAcceptedPathForTesting().size(), 2u);
        }
    }
}

TEST_F(SCGTest, ExactNewtonThenLbfgsMatchesAFreshLbfgsFit)
{
    const auto same_point = [](const Eigen::VectorXd& left,
                               const Eigen::VectorXd& right) {
        ASSERT_EQ(left.size(), right.size());
        EXPECT_EQ(0, std::memcmp(left.data(), right.data(),
                                 sizeof(double) *
                                     static_cast<std::size_t>(left.size())));
    };
    for (const bool hssvd: {true, false}) {
        SCOPED_TRACE(hssvd);
        ScgFixtureData sequenced;
        setupScgFixture(sequenced);
        sequenced.model.setHssvdBackend(hssvd);
        sequenced.model.setOptimizationSubsetHistory(0);
        sequenced.model.setRgminWarmStart(false);
        sequenced.model.setScgMaxIterationsForTesting(20);
        sequenced.model.setFitTolerancesForTesting(2.0e-5, 2.0e-5);
        const Eigen::VectorXd opening =
            sequenced.w_ref +
            Eigen::VectorXd::Constant(sequenced.w_ref.size(), 1.0e-3);
        sequenced.model.getSexpAtCovarianceFunction().setParameters(opening);
        const gpr::Observation training =
            makeTwoPointObservation(sequenced.x, sequenced.y);
        sequenced.model.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_OPT);
        sequenced.model.setRgminMethod(RGMIN_RFO);
        sequenced.model.optimize(training);
        EXPECT_FALSE(sequenced.model.failedOptim());
        EXPECT_EQ(sequenced.model.rgminNewtonRouteForTesting(),
                  static_cast<int>(funcmin::RgminOpt::NewtonRoute::Completed));

        sequenced.model.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::MAP_LBFGS);
        // A later fit on a model that has already converged replaces an
        // empty mask with a full refit. The fresh fit still applies the
        // amplitude-only identifiability mask, so install that same mask
        // before the second fit.
        const Eigen::Index lengths =
            sequenced.model.getSexpAtCovarianceFunction()
                .getLengthScaleRef()
                .size();
        const bool fit_noise =
            sequenced.model.getLikGaussian().getOptimizeSigma2();
        std::vector<bool> amplitude_only(
            static_cast<std::size_t>(1 + lengths) + (fit_noise ? 1u : 0u),
            true);
        std::fill(
            amplitude_only.begin() + 1,
            amplitude_only.begin() + static_cast<std::size_t>(1 + lengths),
            false);
        sequenced.model.setHyperparameterActiveMaskForTesting(amplitude_only);
        sequenced.model.getSexpAtCovarianceFunction().setParameters(opening);
        sequenced.model.forgetRgminSessions();
        gpr::g_max_cond_k = 0.0;
        sequenced.model.optimize(training);
        const double sequenced_cond = gpr::g_max_cond_k;
        const Eigen::VectorXd sequenced_theta =
            sequenced.model.fittedKernelParameters();
        const std::vector<Eigen::VectorXd> sequenced_path =
            sequenced.model.rgminAcceptedPathForTesting();
        const bool sequenced_cholesky =
            sequenced.model.hssvdObjectiveTraceViaCholeskyForTesting();

        ScgFixtureData fresh;
        setupScgFixture(fresh);
        fresh.model.setHssvdBackend(hssvd);
        fresh.model.setOptimizationSubsetHistory(0);
        fresh.model.setRgminWarmStart(false);
        fresh.model.setScgMaxIterationsForTesting(20);
        fresh.model.setFitTolerancesForTesting(2.0e-5, 2.0e-5);
        fresh.model.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_OPT);
        fresh.model.setRgminMethod(RGMIN_LBFGS);
        fresh.model.setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::MAP_LBFGS);
        fresh.model.getSexpAtCovarianceFunction().setParameters(opening);
        gpr::g_max_cond_k = 0.0;
        fresh.model.optimize(training);
        EXPECT_EQ(gpr::g_max_cond_k, sequenced_cond);
        EXPECT_EQ(fresh.model.hssvdObjectiveTraceViaCholeskyForTesting(),
                  sequenced_cholesky);
        same_point(sequenced_theta, fresh.model.fittedKernelParameters());
        const auto& fresh_path = fresh.model.rgminAcceptedPathForTesting();
        ASSERT_EQ(sequenced_path.size(), fresh_path.size());
        for (std::size_t step = 0; step < fresh_path.size(); ++step)
            same_point(sequenced_path[step], fresh_path[step]);
    }
}

// The mode and the method together own exact Newton. The objective switch
// and the live solver switch are that one decision, before the fit and
// after it, for either call order and any starting mode.
TEST_F(SCGTest, ExactNewtonFlagsAgreeForEveryModeAndMethodOrder)
{
    struct Op {
        bool set_mode;
        gpr::HyperparameterOptimizationMode mode;
        rgmin_method_t method;
    };
    const auto inla = gpr::HyperparameterOptimizationMode::INLA;
    const auto scg = gpr::HyperparameterOptimizationMode::SCG;
    const auto map = gpr::HyperparameterOptimizationMode::MAP_LBFGS;
    const auto rgmin_scg = gpr::HyperparameterOptimizationMode::RGMIN_SCG;
    const auto rgmin = gpr::HyperparameterOptimizationMode::RGMIN_OPT;
    const auto mode_op = [](gpr::HyperparameterOptimizationMode mode) {
        return Op{true, mode, RGMIN_LBFGS};
    };
    const auto method_op = [](rgmin_method_t method) {
        return Op{false, inla, method};
    };
    struct Case {
        const char* name;
        std::vector<Op> ops;
        bool exact_fit;
    };
    const std::vector<Case> cases = {
        {"map-then-rfo", {mode_op(map), method_op(RGMIN_RFO)}, false},
        {"map-then-newton", {mode_op(map), method_op(RGMIN_NEWTON)}, false},
        {"rfo-then-map", {method_op(RGMIN_RFO), mode_op(map)}, false},
        {"rfo-then-rgmin", {method_op(RGMIN_RFO), mode_op(rgmin)}, true},
        {"scg-then-rfo-then-rgmin",
         {mode_op(scg), method_op(RGMIN_RFO), mode_op(rgmin)},
         true},
        {"rgmin-scg-then-rfo-then-rgmin",
         {mode_op(rgmin_scg), method_op(RGMIN_RFO), mode_op(rgmin)},
         true},
        {"inla-then-rfo-then-rgmin",
         {mode_op(inla), method_op(RGMIN_RFO), mode_op(rgmin)},
         true},
        {"rgmin-then-rfo", {mode_op(rgmin), method_op(RGMIN_RFO)}, true},
        {"rgmin-then-lbfgs", {mode_op(rgmin), method_op(RGMIN_LBFGS)}, false},
        {"map-then-rfo-then-rgmin",
         {mode_op(map), method_op(RGMIN_RFO), mode_op(rgmin)},
         true},
        {"rgmin-rfo-then-map",
         {mode_op(rgmin), method_op(RGMIN_RFO), mode_op(map)},
         false},
        {"rgmin-rfo-then-lbfgs",
         {mode_op(rgmin), method_op(RGMIN_RFO), method_op(RGMIN_LBFGS)},
         false},
    };
    const auto owns = [](gpr::HyperparameterOptimizationMode mode,
                         rgmin_method_t method) {
        return mode == gpr::HyperparameterOptimizationMode::RGMIN_OPT &&
               (method == RGMIN_NEWTON || method == RGMIN_RFO);
    };

    for (const Case& item: cases) {
        SCOPED_TRACE(item.name);
        ScgFixtureData data;
        setupScgFixture(data);
        data.model.getSexpAtCovarianceFunction().setParameters(
            data.w_ref + Eigen::VectorXd::Constant(data.w_ref.size(), 1.0e-3));
        data.model.setHssvdBackend(false);
        data.model.setScgMaxIterationsForTesting(20);
        data.model.setFitTolerancesForTesting(2.0e-5, 2.0e-5);
        data.model.setRgminWarmStart(false);

        auto mode = gpr::HyperparameterOptimizationMode::INLA;
        rgmin_method_t method = RGMIN_LBFGS;
        bool method_set = false;
        for (const Op& op: item.ops) {
            if (op.set_mode) {
                data.model.setHyperparameterOptimizationMode(op.mode);
                mode = op.mode;
            } else {
                data.model.setRgminMethod(op.method);
                method = op.method;
                method_set = true;
            }
            const rgmin_method_t applied =
                (mode == rgmin && !method_set) ? RGMIN_LBFGS : method;
            const bool exact = owns(mode, applied);
            EXPECT_EQ(data.model.rgminObjectiveExactNewtonForTesting(),
                      data.model.rgminSolverExactNewtonForTesting());
            EXPECT_EQ(data.model.rgminObjectiveExactNewtonForTesting(), exact);
            EXPECT_EQ(data.model.rgminSolverExactNewtonForTesting(), exact);
            // MAP_LBFGS already holds the live solver. Newton or RFO must
            // not be written onto it while exact Newton is off: the
            // session stays L-BFGS, which is the method the fit runs.
            if (mode == map && !exact &&
                (method == RGMIN_NEWTON || method == RGMIN_RFO)) {
                EXPECT_EQ(data.model.rgminSolverMethodForTesting(),
                          RGMIN_LBFGS);
            }
        }

        gpr::g_max_cond_k = 0.0;
        data.model.optimize(makeTwoPointObservation(data.x, data.y));
        const double cond = gpr::g_max_cond_k;
        const bool exact = data.model.rgminObjectiveExactNewtonForTesting();
        EXPECT_EQ(data.model.rgminSolverExactNewtonForTesting(), exact);
        EXPECT_EQ(exact, item.exact_fit);
        EXPECT_FALSE(data.model.failedOptim());
        if (item.exact_fit) {
            EXPECT_EQ(
                data.model.rgminNewtonRouteForTesting(),
                static_cast<int>(funcmin::RgminOpt::NewtonRoute::Completed));
            EXPECT_GT(cond, 0.0);
            EXPECT_EQ(data.model.rgminSolverMethodForTesting(), RGMIN_RFO);
        } else {
            EXPECT_EQ(
                data.model.rgminNewtonRouteForTesting(),
                static_cast<int>(funcmin::RgminOpt::NewtonRoute::NotSelected));
            EXPECT_EQ(cond, 0.0);
            EXPECT_EQ(data.model.rgminSolverMethodForTesting(), RGMIN_LBFGS);
        }
    }
}

TEST_F(SCGTest, ExactNewtonBudgetExhaustionIsNotReportedAsIndefinite)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.w = data.w_ref + Eigen::VectorXd::Constant(data.w_ref.size(), 1.0e-3);
    data.settings.common.max_iter = 1;
    data.settings.common.tolerance_func = 1.0e-12;
    data.settings.common.tolerance_sol = 1.0e-12;
    funcmin::RgminOpt optimizer;
    optimizer.setExactNewton(true);
    optimizer.setAlgorithmSettings(data.settings);
    optimizer.optimize(
        data.x, data.x_ind, data.y, data.w,
        &gpr::GaussianProcessRegression::evaluateEnergyAndGradient, data.model,
        0.0);
    EXPECT_TRUE(optimizer.failedOptim);
    EXPECT_TRUE(optimizer.exhaustedIterationBudget);
    EXPECT_EQ(optimizer.newtonRoute(),
              funcmin::RgminOpt::NewtonRoute::IterationBudget);
}

TEST_F(SCGTest, ExactNewtonDecouplesFrozenParametersFromTheHessian)
{
    CoupledLengthscaleSubspaceBowl objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 20;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1.0e-12;
    settings.common.tolerance_sol = 1.0e-12;
    funcmin::MapObjectiveConfig config;
    config.active_parameters = {true, false};
    funcmin::RgminOpt optimizer;
    optimizer.setExactNewton(true);
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta(2);
    theta << 3.0, 2.0;
    const std::uint64_t frozen_bits = std::bit_cast<std::uint64_t>(theta(1));
    optimizer.optimize(
        gpr::EigenMatrix::Zero(1, 1), Eigen::VectorXd::Zero(1),
        Eigen::VectorXd::Zero(1), theta,
        &CoupledLengthscaleSubspaceBowl::evaluateEnergyAndGradient, objective,
        0.0, Eigen::VectorXd(), &config);

    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(optimizer.newtonRoute(),
              funcmin::RgminOpt::NewtonRoute::Completed);
    EXPECT_NEAR(theta(0), -1.0, 1.0e-10);
    EXPECT_EQ(std::bit_cast<std::uint64_t>(theta(1)), frozen_bits);
    EXPECT_EQ(optimizer.acceptedSteps(), 1u);
    EXPECT_EQ(optimizer.logicalObjectiveWork(), 2u);
    EXPECT_EQ(optimizer.physicalObjectiveWork(), 2u);
}

TEST_F(SCGTest, ExactNewtonLabelsInvalidActiveMaskConfiguration)
{
    CoupledLengthscaleSubspaceBowl objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 20;
    funcmin::MapObjectiveConfig config;
    config.active_parameters = {true};
    funcmin::RgminOpt optimizer;
    optimizer.setExactNewton(true);
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = Eigen::Vector2d(3.0, 2.0);
    optimizer.optimize(
        gpr::EigenMatrix::Zero(1, 1), Eigen::VectorXd::Zero(1),
        Eigen::VectorXd::Zero(1), theta,
        &CoupledLengthscaleSubspaceBowl::evaluateEnergyAndGradient, objective,
        0.0, Eigen::VectorXd(), &config);
    EXPECT_TRUE(optimizer.failedOptim);
    EXPECT_EQ(optimizer.newtonRoute(),
              funcmin::RgminOpt::NewtonRoute::InvalidConfiguration);
    EXPECT_EQ(optimizer.logicalObjectiveWork(), 0u);
}

TEST_F(SCGTest, ExactNewtonLabelsWallClockStop)
{
    CoupledLengthscaleSubspaceBowl objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 20;
    settings.common.stop_requested = [] { return true; };
    funcmin::RgminOpt optimizer;
    optimizer.setExactNewton(true);
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = Eigen::Vector2d(3.0, 2.0);
    optimizer.optimize(
        gpr::EigenMatrix::Zero(1, 1), Eigen::VectorXd::Zero(1),
        Eigen::VectorXd::Zero(1), theta,
        &CoupledLengthscaleSubspaceBowl::evaluateEnergyAndGradient, objective,
        0.0);
    EXPECT_TRUE(optimizer.failedOptim);
    EXPECT_FALSE(optimizer.exhaustedIterationBudget);
    EXPECT_EQ(optimizer.newtonRoute(),
              funcmin::RgminOpt::NewtonRoute::WallClockStopped);
}

TEST_F(SCGTest, RefusedExactNewtonDoesNotKeepAmplitudeRestore)
{
    ScgFixtureData data;
    setupScgFixture(data);
    data.model.setHssvdBackend(false);
    data.model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::LOO);
    data.model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    data.model.setRgminMethod(RGMIN_RFO);
    data.model.setScgMaxIterationsForTesting(2);
    data.model.setOptimizationSubsetHistory(0);
    data.model.getSexpAtCovarianceFunction().setMagnSigma2(1.0e8);
    const Eigen::VectorXd before = data.model.fittedKernelParameters();
    ASSERT_EQ(before.size(), 3);
    ASSERT_GT(before(0), 10.0);

    data.model.optimize(makeTwoPointObservation(data.x, data.y));

    const Eigen::VectorXd after = data.model.fittedKernelParameters();
    const int route = data.model.rgminNewtonRouteForTesting();
    EXPECT_TRUE(data.model.failedOptim());
    // LOO has no analytic Hessian. The fit may report that directly, or
    // SolverFailure when the final objective restore cannot be replayed.
    // Either way the amplitude snap must not replace the input theta.
    EXPECT_TRUE(
        route == static_cast<int>(
                     funcmin::RgminOpt::NewtonRoute::UnavailableHessian) ||
        route ==
            static_cast<int>(funcmin::RgminOpt::NewtonRoute::SolverFailure))
        << "route " << route;
    ASSERT_EQ(after.size(), before.size());
    EXPECT_EQ(0, std::memcmp(
                     after.data(), before.data(),
                     sizeof(double) * static_cast<std::size_t>(before.size())))
        << "a refused exact-Newton fit kept a different theta";
}

TEST_F(SCGTest, RgminMapStepRequiresObjectiveDecrease)
{
    struct ScaledBowl {
        void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                       const gpr::EigenMatrix&,
                                       const Eigen::VectorXd&,
                                       const Eigen::VectorXd&,
                                       gpr::EnergyAndGradient& eg)
        {
            eg.gradient = 10.0 * w;
            eg.energy = 5.0 * w.squaredNorm();
        }
    } objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 1;
    settings.common.report_level = 0;
    funcmin::RgminOpt optimizer;
    optimizer.setAlgorithmSettings(settings);
    funcmin::MapObjectiveConfig cfg;
    Eigen::VectorXd theta = Eigen::Vector3d(2.0, -4.0, 5.0);
    const double initial_value = 5.0 * theta.squaredNorm();
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd index(0), y(0);
    optimizer.optimize(x, index, y, theta,
                       &ScaledBowl::evaluateEnergyAndGradient, objective, 0.0,
                       Eigen::VectorXd(), &cfg);
    EXPECT_LT(5.0 * theta.squaredNorm(), initial_value);
}

namespace {
struct PersistentFitBowl {
    void evaluate(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& eg)
    {
        Eigen::Matrix3d hessian;
        hessian << 4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0;
        eg.gradient = hessian * w;
        eg.energy = 0.5 * w.dot(eg.gradient);
    }
};
}  // namespace

TEST_F(SCGTest, RgminFailedFitDoesNotSeedPersistentSession)
{
    PersistentFitBowl objective;
    funcmin::RgminOpt optimizer;
    optimizer.setPersistentSession(true);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 1;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    optimizer.setAlgorithmSettings(settings);
    funcmin::MapObjectiveConfig cfg;
    Eigen::VectorXd theta = Eigen::Vector3d(2.0, -4.0, 5.0);
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd index(0), y(0);
    optimizer.optimize(x, index, y, theta, &PersistentFitBowl::evaluate,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    ASSERT_TRUE(optimizer.failedOptim);
    ASSERT_TRUE(optimizer.exhaustedIterationBudget);
    ASSERT_EQ(optimizer.warmStarts(), 0u);
    settings.common.max_iter = 200;
    optimizer.setAlgorithmSettings(settings);
    optimizer.optimize(x, index, y, theta, &PersistentFitBowl::evaluate,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(optimizer.warmStarts(), 0u);
    EXPECT_LT(theta.norm(), 1e-9);
}

TEST_F(SCGTest, RgminPersistentSessionRespectsAChangedActiveSubspace)
{
    PersistentFitBowl objective;
    funcmin::RgminOpt optimizer;
    optimizer.setPersistentSession(true);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 200;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    optimizer.setAlgorithmSettings(settings);
    funcmin::MapObjectiveConfig cfg;
    Eigen::VectorXd theta = Eigen::Vector3d(2.0, -4.0, 5.0);
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd index(0), y(0);
    optimizer.optimize(x, index, y, theta, &PersistentFitBowl::evaluate,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    ASSERT_FALSE(optimizer.failedOptim);
    theta = Eigen::Vector3d(2.0, -4.0, 5.0);
    cfg.active_parameters = {true, false, true};
    optimizer.optimize(x, index, y, theta, &PersistentFitBowl::evaluate,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(optimizer.warmStarts(), 0u);
    EXPECT_EQ(theta(1), -4.0);
    EXPECT_NEAR(theta(0), 1.0, 1e-9);
    EXPECT_NEAR(theta(2), 2.0, 1e-9);
}

TEST_F(SCGTest, RgminPersistentSessionKeepsEquivalentFullMasks)
{
    PersistentFitBowl objective;
    funcmin::RgminOpt optimizer;
    optimizer.setPersistentSession(true);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 200;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    optimizer.setAlgorithmSettings(settings);
    funcmin::MapObjectiveConfig cfg;
    Eigen::VectorXd theta = Eigen::Vector3d(2.0, -4.0, 5.0);
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd index(0), y(0);
    optimizer.optimize(x, index, y, theta, &PersistentFitBowl::evaluate,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    ASSERT_FALSE(optimizer.failedOptim);
    ASSERT_EQ(optimizer.warmStarts(), 0u);

    theta = Eigen::Vector3d(2.0, -4.0, 5.0);
    cfg.active_parameters = {true, true, true};
    optimizer.optimize(x, index, y, theta, &PersistentFitBowl::evaluate,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(optimizer.warmStarts(), 1u);
    EXPECT_LT(theta.norm(), 1e-9);
}

TEST_F(SCGTest, RgminPersistentSessionReleasesRemovedBounds)
{
    PersistentFitBowl objective;
    funcmin::RgminOpt optimizer;
    optimizer.setPersistentSession(true);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 200;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    optimizer.setAlgorithmSettings(settings);
    optimizer.setBox(Eigen::Vector3d::Ones(), Eigen::Vector3d::Constant(3.0));
    funcmin::MapObjectiveConfig cfg;
    Eigen::VectorXd theta = Eigen::Vector3d::Constant(2.0);
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd index(0), y(0);
    optimizer.optimize(x, index, y, theta, &PersistentFitBowl::evaluate,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    ASSERT_FALSE(optimizer.failedOptim);
    ASSERT_LT((theta - Eigen::Vector3d::Ones()).norm(), 1e-9);

    optimizer.setBox(Eigen::VectorXd(), Eigen::VectorXd());
    optimizer.optimize(x, index, y, theta, &PersistentFitBowl::evaluate,
                       objective, 0.0, Eigen::VectorXd(), &cfg);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(optimizer.warmStarts(), 1u);
    EXPECT_LT(theta.norm(), 1e-9);
}

TEST_F(SCGTest, RgminBoxFitConvergesWithAnInactiveLengthscale)
{
    LengthscaleSubspaceBowl objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 200;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    settings.active_parameters = {true, true, false};
    funcmin::RgminOpt optimizer;
    optimizer.setAlgorithmSettings(settings);
    const double inf = std::numeric_limits<double>::infinity();
    optimizer.setBox(Eigen::Vector3d(0.5, -inf, -5.0),
                     Eigen::Vector3d(inf, 0.5, -5.0));
    Eigen::VectorXd theta = Eigen::Vector3d(3.0, -4.0, -5.0);
    const gpr::EigenMatrix x = gpr::EigenMatrix::Zero(1, 1);
    const Eigen::VectorXd index = Eigen::VectorXd::Zero(1);
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(1);
    optimizer.optimize(x, index, y, theta,
                       &LengthscaleSubspaceBowl::evaluateEnergyAndGradient,
                       objective, 0.0);
    ASSERT_FALSE(optimizer.failedOptim);
    EXPECT_NEAR(theta(0), 0.5, 1e-10);
    EXPECT_NEAR(theta(1), 0.5, 1e-10);
    EXPECT_EQ(theta(2), -5.0);
}

TEST_F(SCGTest, RgminSolversRetainTheSuppliedMapObjective)
{
    funcmin::RgminScg scg_optimizer;
    checkSuppliedMapObjective(scg_optimizer);
    funcmin::RgminOpt lbfgs_optimizer;
    checkSuppliedMapObjective(lbfgs_optimizer);
}

struct JitteringFlatObjective {
    int calls = 0;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++calls;
        // The objective drops by an ulp-scale amount per evaluation, inside
        // tolerance_func. Distinct positions alternate the second gradient
        // component by a factor of two, far outside a sqrt(eps) band, so a
        // falling-gradient test resets every other accepted step.
        eg.energy = 10.0 - 1e-8 * static_cast<double>(calls);
        // A step of this flat problem evaluates the objective four times.
        // The accepted evaluation therefore alternates between the two
        // slopes, and a falling-gradient test never fills the memory.
        const double jitter = ((calls / 4) % 2 == 0) ? -2.0e-4 : -1.0e-4;
        eg.gradient = Eigen::VectorXd::Zero(w.size());
        eg.gradient(0) = -1.0e-4;
        eg.gradient(1) = jitter;
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double& value)
    {
        value = 0.0;
        return true;
    }
};

TEST_F(SCGTest, FiniteBudgetLbfgsStopsOnAJitteringFlatObjective)
{
    JitteringFlatObjective objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 80;
    settings.common.tolerance_func = 1e-3;
    settings.common.tolerance_sol = 1e-12;
    settings.common.report_level = 0;
    funcmin::RgminOpt optimizer;
    // The window is this memory. The accepted gradient alternates by more
    // than an ulp, so a sqrt(eps) band resets and spends max_iter. The
    // alternation is smaller than tolerance_func, so the flat-objective
    // scale still fills the window.
    optimizer.setMemory(10);
    optimizer.setMaxMove(0.05);
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = Eigen::VectorXd::Constant(2, 1.0);
    const gpr::EigenMatrix x = gpr::EigenMatrix::Zero(1, 1);
    const Eigen::VectorXd index = Eigen::VectorXd::Zero(1);
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(1);
    optimizer.optimize(x, index, y, theta,
                       &JitteringFlatObjective::evaluateEnergyAndGradient,
                       objective, 0.0);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_LT(objective.calls, settings.common.max_iter);
}

struct FallingGradientObjective {
    int calls = 0;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        ++calls;
        // Flat against tolerance_func. The slope falls by more than that
        // tolerance as the first coordinate advances, so the step is not a
        // plateau.
        eg.energy = 10.0 - 1e-8 * static_cast<double>(calls);
        // Four evaluations per accepted step. The slope at those points
        // falls by 0.01, more than tolerance_func, until it reaches the floor.
        const double slope =
            -std::max(0.05, 0.5 - 0.01 * static_cast<double>(calls / 4));
        eg.gradient = Eigen::VectorXd::Constant(w.size(), slope);
        (void)w;
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double& value)
    {
        value = 0.0;
        return true;
    }
};

TEST_F(SCGTest, FiniteBudgetLbfgsKeepsGoingWhileTheGradientFalls)
{
    FallingGradientObjective objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 80;
    settings.common.tolerance_func = 1e-3;
    settings.common.tolerance_sol = 1e-12;
    settings.common.report_level = 0;
    funcmin::RgminOpt optimizer;
    optimizer.setMemory(10);
    optimizer.setMaxMove(0.5);
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = Eigen::VectorXd::Constant(2, 1.0);
    const gpr::EigenMatrix x = gpr::EigenMatrix::Zero(1, 1);
    const Eigen::VectorXd index = Eigen::VectorXd::Zero(1);
    const Eigen::VectorXd y = Eigen::VectorXd::Zero(1);
    optimizer.optimize(x, index, y, theta,
                       &FallingGradientObjective::evaluateEnergyAndGradient,
                       objective, 0.0);
    // An objective-only plateau stops after one memory of flat steps
    // (about 200 evaluations here). Keeping the steps whose gradient
    // falls by more than that flat scale spends more.
    EXPECT_GT(objective.calls, 300);
}

#endif

TEST_F(SCGTest, PosteriorResolvedStepIsForceSigmaOverCurvature)
{
    EXPECT_DOUBLE_EQ(atmd::posteriorResolvedStep(0.5, -4.0), 0.125);
    EXPECT_DOUBLE_EQ(atmd::posteriorResolvedStep(0.5, 4.0), 0.125);
    EXPECT_EQ(atmd::posteriorResolvedStep(0.0, -4.0), 0.0);
    EXPECT_EQ(
        atmd::posteriorResolvedStep(0.5, std::numeric_limits<double>::quiet_NaN()),
        0.0);
    // Error inside the posterior and the resolution inside the failed step:
    // undo the shrink up to the resolution. Error past the posterior undoes
    // only the fraction sigma/error.
    EXPECT_DOUBLE_EQ(
        atmd::rejectedTrialRadius(0.03, 0.20, 0.40, -4.0, 0.20), 0.10);
    EXPECT_DOUBLE_EQ(
        atmd::rejectedTrialRadius(0.03, 0.20, 0.20, -4.0, 0.10), 0.05);
    EXPECT_DOUBLE_EQ(
        atmd::rejectedTrialRadius(0.03, 0.20, 0.20, -4.0, 0.40), 0.04);
    // Resolution beyond the step, and the curvature does not cover the
    // worsening: the shrink stands. A near-zero curvature does not reopen
    // the failed displacement either.
    EXPECT_DOUBLE_EQ(
        atmd::rejectedTrialRadius(0.03, 0.10, 0.40, -1.0, 0.20, 0.50), 0.03);
    EXPECT_NEAR(
        atmd::rejectedTrialRadius(0.03, 0.10, 4.0, -1e-8, 1.0, 0.2), 0.03,
        1e-9);
    // Worsening inside one sigma and |curvature| * displacement covers it,
    // and the step carried its own residual: put the radius back.
    // 0.033, 0.067, sigma 1.5, curvature -14, error 3, increase 0.74.
    EXPECT_NEAR(atmd::rejectedTrialRadius(0.033, 0.067, 1.5, -14.0, 3.0, 0.74,
                                          false),
                0.067, 1e-12);
    // The same coverage on a step that left a larger residual on a
    // transverse mode than on the modes it moved: the radius did not bound
    // that residual, so the shrink stands. 0.0125, 0.025, sigma 0.207,
    // curvature -7.58, error 0.391, increase 0.061.
    EXPECT_NEAR(atmd::rejectedTrialRadius(0.0125, 0.02507, 0.207, -7.582, 0.391,
                                          0.061, true),
                0.0125, 1e-12);
    EXPECT_NEAR(atmd::rejectedTrialRadius(0.0125, 0.02507, 0.207, -7.582, 0.391,
                                          0.061, false),
                0.02507, 1e-12);
}

TEST_F(SCGTest, HermiteCartesianActionCancelsOppositeWeights)
{
    Eigen::MatrixXd jacobian(1, 1);
    jacobian << 1.0;
    constexpr int n = 512;
    Eigen::MatrixXd residuals = Eigen::MatrixXd::Ones(n, 1);
    Eigen::MatrixXd force_weights = Eigen::MatrixXd::Zero(n, 1);
    Eigen::VectorXd energy = Eigen::VectorXd::Zero(n);
    // Exact in double, and larger than a float mantissa, so a product that
    // drops the cancelled residual returns -2 instead of the analytic +2.
    const double cancelled = std::ldexp(1.0, 40);
    for (int i = 0; i < n; i += 2) {
        energy(i) = cancelled;
        energy(i + 1) = -cancelled;
    }
    energy(n - 1) += 1.0;
    const double residual = 1.0;
    Eigen::VectorXd force_kernel = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd force_dots = Eigen::VectorXd::Zero(n);
    Eigen::MatrixXd direction(1, 1);
    direction << 1.0;
    const Eigen::MatrixXd action = gpr::hssvdHermiteCartesianAction(
        jacobian, residuals, force_weights, energy, force_kernel, force_dots,
        residual, 0.0, direction);
    // desc = -2 * residual + 4 * residual for a unit Jacobian and unit
    // residuals. The bound is one ulp of the cancelled scale per row.
    const double expected = 2.0 * residual;
    const double ulp =
        std::numeric_limits<double>::epsilon() * cancelled * static_cast<double>(n);
    ASSERT_EQ(action.size(), 1);
    EXPECT_NEAR(action(0, 0), expected, ulp);
}

TEST_F(SCGTest, FullObservationOptimizationPredicateTracksSubsetCap)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const gpr::Observation small_obs = makeTwoPointObservation(data.x, data.y);
    EXPECT_TRUE(
        data.model.usesFullObservationForHyperparameterOptimization(small_obs));

    gpr::Observation large_obs;
    constexpr int rows = 64;
    large_obs.R.resize(rows, small_obs.R.cols());
    large_obs.E.resize(1, rows);
    large_obs.G.resize(rows, small_obs.G.cols());
    for (int row = 0; row < rows; ++row) {
        const int src = row % small_obs.R.rows();
        large_obs.R.row(row) = small_obs.R.row(src);
        large_obs.E(0, row) = small_obs.E(0, src);
        large_obs.G.row(row) = small_obs.G.row(src);
    }

    EXPECT_FALSE(
        data.model.usesFullObservationForHyperparameterOptimization(large_obs));
}

TEST_F(SCGTest,
       calculatePotentialLaplaceMixesOverGridAndMatchesMAPAtQuadraticLimit)
{
    // On a freshly-fitted GP whose log-posterior at theta* is well-
    // approximated by its Gaussian surrogate, the Laplace mixture mean
    // should agree with the MAP point prediction up to a small fraction
    // of the per-point variance -- because in the quadratic-phi limit
    // rho_k = 1 for all k and the grid is designed to integrate z*z^T
    // exactly, so the mean of the mixture equals the MAP mean.
    ScgFixtureData data;
    setupScgFixture(data);

    // Evaluate energy+gradient at the reference hyperparameters so the
    // hyperparameter state is consistent with `data.w`. `evaluateEnergyAnd-
    // Gradient` does not populate the GP's training-set members
    // (`R_matrix`, `R_indices`, `energy_and_gradient`, `L`, `alpha`); the
    // dimer/NEB convention is to follow it with `updateModelWithFullData`
    // (or `optimize()`) before calling `calculatePotential`. The latter
    // dereferences `R_matrix.rows()` to size its predict buffers and would
    // crash on an empty model state.
    Eigen::VectorXd grad(data.w.size());
    double energy = 0.0;
    gpr::EnergyAndGradient eg(energy, grad);
    data.model.evaluateEnergyAndGradient(data.w, data.x, data.x_ind, data.y,
                                         eg);

    // Build the training observation that backs the predict path. data.x
    // has 14 rows = 2 observations * (1 energy + 6 gradient) per the
    // assembleMatrixOfRepetitiveCoordinates layout. data.y mirrors the
    // same layout: data.y(0..1) are the energies, data.y(2..13) are the
    // 12 gradient components in column-major (per-dim contiguous) order.
    gpr::Observation obs_train;
    obs_train.R.resize(2, 6);
    obs_train.E.resize(1, 2);
    obs_train.G.resize(2, 6);
    obs_train.R = data.x.topRows(2);
    obs_train.E(0, 0) = data.y(0);
    obs_train.E(0, 1) = data.y(1);
    for (int dim = 0; dim < 6; ++dim) {
        obs_train.G(0, dim) = data.y(2 + 2 * dim);
        obs_train.G(1, dim) = data.y(3 + 2 * dim);
    }
    data.model.updateModelWithFullData(obs_train);

    // Use a handful of training points as the "prediction" target so
    // calculatePotential has something meaningful to predict against.
    gpr::Observation img_map;
    img_map.R = data.x.topRows(3);
    gpr::Observation img_lap = img_map;
    data.model.calculatePotential(img_map);
    data.model.calculatePotentialLaplace(img_lap);

    // Outputs must be finite and same shape.
    ASSERT_EQ(img_map.E.cols(), img_lap.E.cols());
    ASSERT_EQ(img_map.G.rows(), img_lap.G.rows());
    for (Eigen::Index i = 0; i < img_map.E.size(); ++i) {
        ASSERT_TRUE(std::isfinite(img_lap.E(i)))
            << "Laplace mean NaN at energy index " << i;
    }

    // Agreement is within 10% (relative) on this fixture: the curvature
    // at the SCG-found MAP is not perfectly quadratic, so some grid
    // spread is expected.
    const double scale = std::max({1.0, img_map.E.cwiseAbs().maxCoeff(),
                                   img_lap.E.cwiseAbs().maxCoeff()});
    for (Eigen::Index i = 0; i < img_map.E.size(); ++i) {
        EXPECT_NEAR(img_lap.E(i), img_map.E(i), 0.10 * scale)
            << "Laplace mean diverges from MAP at index " << i;
    }
}

TEST_F(SCGTest, inlaOptimizerModeBuildsFiniteModelWithZeroScgIterations)
{
    ScgFixtureData data;
    setupScgFixture(data);

    data.model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::INLA);
    data.model.setScgMaxIterationsForTesting(0);

    gpr::Observation obs_train;
    obs_train.R.resize(2, 6);
    obs_train.E.resize(1, 2);
    obs_train.G.resize(2, 6);
    obs_train.R = data.x.topRows(2);
    obs_train.E(0, 0) = data.y(0);
    obs_train.E(0, 1) = data.y(1);
    for (int dim = 0; dim < 6; ++dim) {
        obs_train.G(0, dim) = data.y(2 + 2 * dim);
        obs_train.G(1, dim) = data.y(3 + 2 * dim);
    }

    data.model.optimize(obs_train);

    EXPECT_EQ(data.model.getHyperparameterOptimizationMode(),
              gpr::HyperparameterOptimizationMode::INLA);
    EXPECT_TRUE(data.model.hasBeenOptimized());
    EXPECT_FALSE(data.model.failedOptim());

    gpr::Observation query;
    query.R = data.x.topRows(2);
    data.model.calculatePotential(query);
    ASSERT_EQ(query.E.cols(), 2);
    for (Eigen::Index i = 0; i < query.E.size(); ++i) {
        EXPECT_TRUE(std::isfinite(query.E(i)));
    }
}

TEST_F(SCGTest, mapLbfgsOptimizerModeBuildsFiniteModel)
{
    ScgFixtureData data;
    setupScgFixture(data);

    data.model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::MAP_LBFGS);

    gpr::Observation obs_train;
    obs_train.R.resize(2, 6);
    obs_train.E.resize(1, 2);
    obs_train.G.resize(2, 6);
    obs_train.R = data.x.topRows(2);
    obs_train.E(0, 0) = data.y(0);
    obs_train.E(0, 1) = data.y(1);
    for (int dim = 0; dim < 6; ++dim) {
        obs_train.G(0, dim) = data.y(2 + 2 * dim);
        obs_train.G(1, dim) = data.y(3 + 2 * dim);
    }

    data.model.optimize(obs_train);

    EXPECT_EQ(data.model.getHyperparameterOptimizationMode(),
              gpr::HyperparameterOptimizationMode::MAP_LBFGS);
    EXPECT_TRUE(data.model.hasBeenOptimized());
    EXPECT_FALSE(data.model.failedOptim());

    gpr::Observation query;
    query.R = data.x.topRows(2);
    data.model.calculatePotential(query);
    ASSERT_EQ(query.E.cols(), 2);
    for (Eigen::Index i = 0; i < query.E.size(); ++i) {
        EXPECT_TRUE(std::isfinite(query.E(i)));
    }
}

TEST_F(SCGTest, parameterOptimizerSelectionsUseAuthoritativeBackend)
{
#ifdef USE_RGMIN
    const char* expected_backend = "rgmin";
#else
    const char* expected_backend = "builtin";
#endif
    for (const auto mode: {HyperparameterOptimizationMode::SCG,
                           HyperparameterOptimizationMode::MAP_LBFGS}) {
        ScgFixtureData data;
        setupScgFixture(data);
        data.model.setHyperparameterOptimizationMode(mode);
        EXPECT_STREQ(data.model.getHyperparameterOptimizerBackend(),
                     expected_backend);
    }
    for (const char* algorithm: {"SCG_opt", "MAP_LBFGS_opt"}) {
        SCOPED_TRACE(algorithm);
        InputParameters parameters;
        parameters.optimization_alg.value = algorithm;
        ScgFixtureData data;
        setupScgFixture(data, parameters);
        EXPECT_STREQ(data.model.getHyperparameterOptimizerBackend(),
                     expected_backend);
    }
}

TEST_F(SCGTest, optInLeaveOneOutObjectiveRoutesThroughOptimizer)
{
    ScgFixtureData data;
    setupScgFixture(data);

    data.model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::MAP_LBFGS);
    data.model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::LOO);
    data.model.setHssvdBackend(true);
    data.model.setHssvdObjectiveContractions(true);
    data.model.resetLeaveOneOutObjectiveEvaluationsForTesting();

    data.model.optimize(makeTwoPointObservation(data.x, data.y));

    EXPECT_EQ(data.model.getHyperparameterObjectiveMode(),
              gpr::HyperparameterObjectiveMode::LOO);
    EXPECT_GT(data.model.leaveOneOutObjectiveEvaluationsForTesting(), 0U);
    EXPECT_NEAR(data.model.hssvdBasisConditionNumberForTesting(), 1.0, 1.0e-8);
    EXPECT_FALSE(data.model.failedOptim());

    // WR 5.9 is the NLML Hessian. LOO must not consume it.
    double loo_curvature = 0.0;
    ASSERT_FALSE(data.model.evaluateDirectionalCurvature(
        data.x_ind, data.x, data.y, data.w, loo_curvature));
    EXPECT_FALSE(std::isfinite(loo_curvature));
}

void expectInlaOptimizerEscapesTinyHeuristicLengthscaleSeed(
    gpr::GaussianProcessRegression& model, const Eigen::VectorXd& y,
    const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    const auto initial_lengths =
        model.getSexpAtCovarianceFunction().getLengthScaleRef();
    ASSERT_GT(initial_lengths.size(), 0);
    const double initial_max_length = initial_lengths.maxCoeff();
    ASSERT_LT(initial_max_length, 1.0e-2);
    const Eigen::VectorXd initial_parameters =
        model.getSexpAtCovarianceFunction().combineParameters();
    Eigen::VectorXd seed_gradient(initial_parameters.size());
    double seed_energy = 0.0;
    gpr::EnergyAndGradient seed_eg(seed_energy, seed_gradient);
    model.evaluateEnergyAndGradient(initial_parameters, x, x_ind, y, seed_eg);
    ASSERT_TRUE(std::isfinite(seed_energy));

    model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::INLA);
    model.setScgMaxIterationsForTesting(0);
    const double initial_noise = model.getLikGaussian().getSigma2();

    gpr::Observation obs_train;
    obs_train.R.resize(2, 6);
    obs_train.E.resize(1, 2);
    obs_train.G.resize(2, 6);
    obs_train.R = x.topRows(2);
    obs_train.E(0, 0) = y(0);
    obs_train.E(0, 1) = y(1);
    for (int dim = 0; dim < 6; ++dim) {
        obs_train.G(0, dim) = y(2 + 2 * dim);
        obs_train.G(1, dim) = y(3 + 2 * dim);
    }

    model.optimize(obs_train);

    EXPECT_FALSE(model.failedOptim());
    EXPECT_NEAR(model.getLikGaussian().getSigma2(), initial_noise,
                10.0 * std::numeric_limits<double>::epsilon());
    const auto final_lengths =
        model.getSexpAtCovarianceFunction().getLengthScaleRef();
    ASSERT_EQ(final_lengths.size(), initial_lengths.size());
    EXPECT_GT(final_lengths.maxCoeff(), 0.1);

    const Eigen::VectorXd final_parameters =
        model.getSexpAtCovarianceFunction().combineParameters();
    Eigen::VectorXd final_gradient(final_parameters.size());
    double final_energy = 0.0;
    gpr::EnergyAndGradient final_eg(final_energy, final_gradient);
    model.evaluateEnergyAndGradient(final_parameters, x, x_ind, y, final_eg);
    ASSERT_TRUE(std::isfinite(final_energy));
    EXPECT_LT(final_energy, seed_energy);
}

TEST_F(SCGTest, inlaOptimizerNewtonModeEscapesTinyHeuristicLengthscaleSeed)
{
    ScgFixtureData data;
    setupScgFixture(data);
    expectInlaOptimizerEscapesTinyHeuristicLengthscaleSeed(data.model, data.y,
                                                           data.x, data.x_ind);
}

#ifdef USE_RGMIN
TEST_F(SCGTest, inlaRgRfoUsesFiniteUnsquashedLogBox)
{
    ScgFixtureData data;
    setupScgFixture(data);

    const Eigen::VectorXd seed =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    data.model.calculateInlaModeLogBoundsForTesting(seed, 1.0e-6, data.x,
                                                    data.y, lower, upper);
    ASSERT_EQ(lower.size(), seed.size());
    ASSERT_EQ(upper.size(), seed.size());
    for (Eigen::Index i = 0; i < lower.size(); ++i) {
        ASSERT_TRUE(std::isfinite(lower(i)));
        ASSERT_TRUE(std::isfinite(upper(i)));
        ASSERT_LT(lower(i), upper(i));
    }

    Eigen::VectorXd theta_mode;
    ASSERT_TRUE(data.model.computeInlaPosteriorModeForTesting(
        data.x, data.x_ind, data.y, theta_mode, nullptr));
    ASSERT_EQ(theta_mode.size(), seed.size());
    ASSERT_TRUE(theta_mode.allFinite());
    for (Eigen::Index i = 0; i < theta_mode.size(); ++i) {
        EXPECT_GE(theta_mode(i), lower(i) - 1.0e-12);
        EXPECT_LE(theta_mode(i), upper(i) + 1.0e-12);
    }
}
#endif

// In-tree NLML product checks and the rgmin parity checks share this
// final-parameter tolerance. Later iterates drift on the fixture's flat
// middle component (the fixture pin itself moved 8e-4 there).
constexpr double kRgminExactFinalTol = 2e-4;

#ifdef USE_RGMIN
namespace {
struct ThrowingRgminObjective {
    bool throw_curvature = false;
    bool throw_nonstandard = false;

    void evaluate(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& result)
    {
        if (!throw_curvature) {
            if (throw_nonstandard) throw 17;
            throw std::runtime_error("residual objective failed");
        }
        result.energy = w.squaredNorm();
        result.gradient = 2.0 * w;
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double&)
    {
        throw std::runtime_error("residual curvature failed");
    }
};

template <typename Optimizer>
bool rejectsThrowingRgminFit(bool curvature, bool nonstandard = false)
{
    Optimizer optimizer;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 0;
    settings.common.report_level = 1;
    settings.curvature_mode = gpr::ScgCurvatureMode::EXACT;
    optimizer.setAlgorithmSettings(settings);
    ThrowingRgminObjective objective{curvature, nonstandard};
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd empty(0);
    Eigen::VectorXd theta = Eigen::VectorXd::Ones(2);
    const funcmin::MapObjectiveConfig configuration;
    optimizer.optimize(x, empty, empty, theta,
                       &ThrowingRgminObjective::evaluate, objective, 0.0, empty,
                       &configuration);
    return optimizer.failedOptim && !optimizer.exhaustedIterationBudget &&
           (theta.array() == 1.0).all();
}

TEST_F(SCGTest, RgminLbfgsContainsObjectiveExceptions)
{
    EXPECT_EXIT(
        std::_Exit(rejectsThrowingRgminFit<funcmin::RgminOpt>(false) ? 0 : 1),
        ::testing::ExitedWithCode(0), "residual objective failed");
}

TEST_F(SCGTest, RgminScgContainsObjectiveExceptions)
{
    EXPECT_EXIT(
        std::_Exit(rejectsThrowingRgminFit<funcmin::RgminScg>(false) ? 0 : 1),
        ::testing::ExitedWithCode(0), "residual objective failed");
}

TEST_F(SCGTest, RgminScgContainsCurvatureExceptions)
{
    EXPECT_EXIT(
        std::_Exit(rejectsThrowingRgminFit<funcmin::RgminScg>(true) ? 0 : 1),
        ::testing::ExitedWithCode(0), "residual curvature failed");
}

TEST_F(SCGTest, RgminLbfgsContainsNonstandardExceptions)
{
    EXPECT_EXIT(
        std::_Exit(rejectsThrowingRgminFit<funcmin::RgminOpt>(false, true) ? 0
                                                                           : 1),
        ::testing::ExitedWithCode(0), "non-standard exception");
}

TEST_F(SCGTest, RgminGradientCallbackContainsObjectiveExceptions)
{
    using Context =
        funcmin::RgminNlmlCtx<ThrowingRgminObjective,
                              decltype(&ThrowingRgminObjective::evaluate)>;
    ThrowingRgminObjective objective;
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd empty(0);
    const funcmin::MapObjectiveConfig configuration;
    Context context(x, empty, empty, objective,
                    &ThrowingRgminObjective::evaluate, configuration, false);
    Eigen::VectorXd theta = Eigen::VectorXd::Ones(2);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(2);
    auto* input = rgmin_tensor_borrow_cpu_f64(theta.data(), theta.size());
    auto* output =
        rgmin_tensor_borrow_cpu_f64(gradient.data(), gradient.size());
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    rgmin_status_t status = RGMIN_SUCCESS;
    EXPECT_NO_THROW(status =
                        funcmin::rgminGrad<Context>(&context, input, output));
    EXPECT_EQ(status, RGMIN_INTERNAL_ERROR);
    EXPECT_TRUE(gradient.array().isNaN().all());
    rgmin_tensor_free(output);
    rgmin_tensor_free(input);
}

// Consecutive-identical w is one visit: dest eval+grad is two callbacks
// at the same point; SCG.inl is one evaluate_penalized.
// FD shares the algorithm and stays inside 1e-10. EXACT prices the
// step with GPR's analytic curvature; dest dots are ndarray, in-tree
// dots are Eigen. The first six visits stay inside 1e-8.
constexpr double kRgminFdVisitTol = 1e-10;
constexpr double kRgminExactVisitTol = 1e-8;

struct NlmlVisit {
    Eigen::VectorXd w;
    double energy = 0.0;
};

struct NlmlTrace {
    std::vector<NlmlVisit> visits;
    void push(const Eigen::VectorXd& w, double energy)
    {
        if (!visits.empty() && visits.back().w.size() == w.size() &&
            (visits.back().w - w).lpNorm<Eigen::Infinity>() == 0.0) {
            return;
        }
        visits.push_back({w, energy});
    }
};

template <typename Model>
struct RecordingNlml {
    Model* model = nullptr;
    NlmlTrace* trace = nullptr;
    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y,
                                   gpr::EnergyAndGradient& eg)
    {
        model->evaluateEnergyAndGradient(w, x, x_ind, y, eg);
        if (trace != nullptr) trace->push(w, eg.energy);
    }
    bool evaluateDirectionalCurvature(const Eigen::VectorXd& x_ind,
                                      const gpr::EigenMatrix& x,
                                      const Eigen::VectorXd& y,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        return model->evaluateDirectionalCurvature(x_ind, x, y, direction,
                                                   curvature);
    }
};

struct RecordingBowl {
    NlmlTrace* trace = nullptr;
    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix&,
                                   const Eigen::VectorXd&,
                                   const Eigen::VectorXd&,
                                   gpr::EnergyAndGradient& eg)
    {
        eg.energy = w.squaredNorm();
        eg.gradient = 2.0 * w;
        if (trace != nullptr) trace->push(w, eg.energy);
    }
    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd& d,
                                      double& curvature)
    {
        curvature = 2.0 * d.squaredNorm();
        return true;
    }
};

TEST_F(SCGTest, RgminWarmAmplitudeRecoveryRetainsFittedLengthscales)
{
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd index(0);
    const Eigen::VectorXd y = (Eigen::Vector2d() << 0.0, 2.0).finished();
    for (const double amplitude: {0.25, 8.0}) {
        LengthscaleSubspaceBowl bowl;
        NlmlTrace trace;
        RecordingNlml<LengthscaleSubspaceBowl> objective{&bowl, &trace};
        Eigen::VectorXd theta(3);
        theta << amplitude, 9.0, -4.0;
        const double anchor =
            funcmin::mapRobustSignalVarianceAnchor(x, y.size(), y, theta);
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = 200;
        settings.common.tolerance_func = 1e-12;
        settings.common.tolerance_sol = 1e-12;
        settings.active_parameters = {true, false, true};
        funcmin::RgminOpt optimizer;
        optimizer.setAlgorithmSettings(settings);
        optimizer.optimize(
            x, index, y, theta,
            &RecordingNlml<LengthscaleSubspaceBowl>::evaluateEnergyAndGradient,
            objective, 0.0);
        ASSERT_FALSE(optimizer.failedOptim);
        ASSERT_FALSE(trace.visits.empty());
        const auto& initial = trace.visits.front().w;
        EXPECT_EQ(initial(0), amplitude == 8.0
                                  ? std::log(funcmin::mapHalfCauchyASq(anchor))
                                  : amplitude);
        EXPECT_EQ(initial(1), 9.0);
        EXPECT_EQ(initial(2), -4.0);
        EXPECT_NEAR(theta(0), 0.0, 1e-10);
        EXPECT_EQ(theta(1), 9.0);
        EXPECT_NEAR(theta(2), 2.0, 1e-10);
    }
}

TEST_F(SCGTest, RgminWarmAmplitudeRecoveryRespectsAFixedAmplitude)
{
    LengthscaleSubspaceBowl objective;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 200;
    settings.active_parameters = {false, true, true};
    funcmin::RgminOpt optimizer;
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta(3);
    theta << 8.0, 9.0, -4.0;
    const gpr::EigenMatrix x(0, 0);
    const Eigen::VectorXd index(0);
    const Eigen::VectorXd y = (Eigen::Vector2d() << 0.0, 2.0).finished();
    optimizer.optimize(x, index, y, theta,
                       &LengthscaleSubspaceBowl::evaluateEnergyAndGradient,
                       objective, 0.0);
    EXPECT_TRUE(optimizer.failedOptim);
    EXPECT_EQ(theta(0), 8.0);
}

void expectMatchingNlmlTraces(const NlmlTrace& tree, const NlmlTrace& ffi,
                              const char* label, double visit_tol,
                              size_t max_count_delta, size_t max_prefix)
{
    size_t ncmp = std::min(tree.visits.size(), ffi.visits.size());
    if (max_prefix > 0 && max_prefix < ncmp) ncmp = max_prefix;
    for (size_t i = 0; i < ncmp; ++i) {
        ASSERT_EQ(tree.visits[i].w.size(), ffi.visits[i].w.size())
            << label << " visit " << i;
        for (gpr::Index_t n = 0; n < tree.visits[i].w.size(); ++n) {
            ASSERT_NEAR(ffi.visits[i].w(n), tree.visits[i].w(n), visit_tol)
                << label << " visit " << i << " w(" << n
                << ") tree=" << tree.visits[i].w(n)
                << " rgmin=" << ffi.visits[i].w(n)
                << " visits tree=" << tree.visits.size()
                << " rgmin=" << ffi.visits.size();
        }
        const bool tree_nan = !std::isfinite(tree.visits[i].energy);
        const bool ffi_nan = !std::isfinite(ffi.visits[i].energy);
        if (tree_nan || ffi_nan) {
            EXPECT_EQ(tree_nan, ffi_nan)
                << label << " visit " << i
                << " energy tree=" << tree.visits[i].energy
                << " rgmin=" << ffi.visits[i].energy;
        } else {
            EXPECT_NEAR(ffi.visits[i].energy, tree.visits[i].energy, visit_tol)
                << label << " visit " << i
                << " energy tree=" << tree.visits[i].energy
                << " rgmin=" << ffi.visits[i].energy;
        }
    }
    const size_t delta = tree.visits.size() > ffi.visits.size()
                             ? tree.visits.size() - ffi.visits.size()
                             : ffi.visits.size() - tree.visits.size();
    EXPECT_LE(delta, max_count_delta)
        << label << " visit count tree=" << tree.visits.size()
        << " rgmin=" << ffi.visits.size();
}

void compareRgminToInTreeFixture(funcmin::SCG& scg, gpr::ScgCurvatureMode mode,
                                 bool check_fixture_pin, double barrier)
{
    ScgFixtureData tree;
    ScgFixtureData ffi;
    setupScgFixture(tree);
    setupScgFixture(ffi);
    tree.settings.curvature_mode = mode;
    ffi.settings.curvature_mode = mode;
    tree.settings.common.tolerance_func = 1e-8;
    tree.settings.common.tolerance_sol = 1e-8;
    ffi.settings.common.tolerance_func = 1e-8;
    ffi.settings.common.tolerance_sol = 1e-8;
    ASSERT_EQ(tree.w.size(), ffi.w.size());
    for (gpr::Index_t n = 0; n < tree.w.size(); ++n) {
        ASSERT_EQ(tree.w(n), ffi.w(n)) << "start w component " << n;
    }

    NlmlTrace tree_trace;
    NlmlTrace ffi_trace;
    RecordingNlml<gpr::GaussianProcessRegression> tree_rec;
    RecordingNlml<gpr::GaussianProcessRegression> ffi_rec;
    tree_rec.model = &tree.model;
    tree_rec.trace = &tree_trace;
    ffi_rec.model = &ffi.model;
    ffi_rec.trace = &ffi_trace;

    scg.setAlgorithmSettings(tree.settings);
    funcmin::RgminScg rgmin_scg;
    rgmin_scg.setAlgorithmSettings(ffi.settings);

    scg.optimize(tree.x, tree.x_ind, tree.y, tree.w,
                 &RecordingNlml<
                     gpr::GaussianProcessRegression>::evaluateEnergyAndGradient,
                 tree_rec, barrier);
    rgmin_scg.optimize(
        ffi.x, ffi.x_ind, ffi.y, ffi.w,
        &RecordingNlml<
            gpr::GaussianProcessRegression>::evaluateEnergyAndGradient,
        ffi_rec, barrier);

    ASSERT_FALSE(scg.failedOptim);
    ASSERT_FALSE(rgmin_scg.failedOptim);
    const bool exact = mode == gpr::ScgCurvatureMode::EXACT;
    const double visit_tol = exact ? kRgminExactVisitTol : kRgminFdVisitTol;
    const double final_tol = exact ? kRgminExactFinalTol : kRgminFdVisitTol;
    expectMatchingNlmlTraces(tree_trace, ffi_trace, "NLML trajectory",
                             visit_tol, exact ? 5 : 0, exact ? 6 : 0);
    ASSERT_EQ(tree.w.size(), ffi.w.size());
    for (gpr::Index_t n = 0; n < tree.w.size(); ++n) {
        EXPECT_NEAR(ffi.w(n), tree.w(n), final_tol)
            << "fitted w(" << n << ") tree=" << tree.w(n)
            << " rgmin=" << ffi.w(n);
    }
    if (check_fixture_pin) {
        for (gpr::Index_t n = 0; n < ffi.w_ref.size(); ++n) {
            EXPECT_NEAR(ffi.w(n), ffi.w_ref(n), 1e-4)
                << "rgmin component " << n << " missed the fixture pin";
        }
    }
}
}  // namespace

TEST_F(SCGTest, RgminScgMatchesInTreeFixtureHyperparameters)
{
    compareRgminToInTreeFixture(scg, gpr::ScgCurvatureMode::FINITE_DIFFERENCE,
                                /*check_fixture_pin=*/true, 0.0);
}

TEST_F(SCGTest, RgminScgMatchesInTreeFixtureExactCurvature)
{
    // w_ref is the FD-stationary pin from SCGTest.optimization. EXACT
    // and FD stop 1e-4 apart on the flat middle component; compare the
    // two solvers on the production curvature path instead.
    compareRgminToInTreeFixture(scg, gpr::ScgCurvatureMode::EXACT,
                                /*check_fixture_pin=*/false, 0.0);
}

TEST_F(SCGTest, RgminScgMatchesInTreeMapBarrierTrajectory)
{
    compareRgminToInTreeFixture(scg, gpr::ScgCurvatureMode::EXACT,
                                /*check_fixture_pin=*/false, 0.25);
}

TEST_F(SCGTest, RgminScgQuadraticBowlMatchesInTreeExactCurvature)
{
    RecordingBowl tree_bowl;
    RecordingBowl ffi_bowl;
    NlmlTrace tree_trace;
    NlmlTrace ffi_trace;
    tree_bowl.trace = &tree_trace;
    ffi_bowl.trace = &ffi_trace;
    Eigen::VectorXd tree_w(2);
    Eigen::VectorXd ffi_w(2);
    tree_w << 3.0, -4.0;
    ffi_w << 3.0, -4.0;
    gpr::EigenMatrix x(1, 1);
    x.setZero();
    Eigen::VectorXd x_ind(1);
    x_ind.setZero();
    Eigen::VectorXd y(1);
    y.setZero();
    gpr::ScgOptimizationSettings settings;
    settings.curvature_mode = gpr::ScgCurvatureMode::EXACT;
    settings.common.max_iter = 50;
    settings.common.tolerance_func = 1e-12;
    settings.common.tolerance_sol = 1e-12;
    scg.setAlgorithmSettings(settings);
    funcmin::RgminScg rgmin_scg;
    rgmin_scg.setAlgorithmSettings(settings);
    scg.optimize(x, x_ind, y, tree_w, &RecordingBowl::evaluateEnergyAndGradient,
                 tree_bowl, 0);
    rgmin_scg.optimize(x, x_ind, y, ffi_w,
                       &RecordingBowl::evaluateEnergyAndGradient, ffi_bowl, 0);
    EXPECT_FALSE(scg.failedOptim);
    EXPECT_FALSE(rgmin_scg.failedOptim);
    expectMatchingNlmlTraces(tree_trace, ffi_trace, "bowl trajectory",
                             kRgminFdVisitTol, 0, 0);
    EXPECT_NEAR(ffi_w(0), tree_w(0), kRgminFdVisitTol);
    EXPECT_NEAR(ffi_w(1), tree_w(1), kRgminFdVisitTol);
    EXPECT_NEAR(ffi_w(0), 0.0, 1e-4);
    EXPECT_NEAR(ffi_w(1), 0.0, 1e-4);
}
#else
TEST_F(SCGTest, RgminScgParityRequiresRgAbi)
{
    // Fail-closed: the d016 NLML identity gate is the dest ABI. A
    // test_scg build that claims USE_RGMIN without dest xts.h does not
    // compile. This arm is the documented compile-out when use_rgmin
    // is off; it does not report trajectory identity.
    SUCCEED();
}
#endif /* USE_RGMIN */

TEST(ArrowheadSpectrum, BorderedKernelMatchesAFreshSolve)
{
    // One appended row whose leading block is the cached kernel. A full
    // DSYEVR of the border must keep the same singular values and the
    // same column space; anything looser changes the HS-SVD basis.
    constexpr Eigen::Index n = 24;
    std::mt19937 rng(20261114);
    std::normal_distribution<double> normal(0.0, 1.0);
    Eigen::MatrixXd factor(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            factor(i, j) = normal(rng);
    Eigen::MatrixXd base = factor * factor.transpose();
    base.diagonal().array() += 1.0e-3;
    base = (0.5 * (base + base.transpose())).eval();

    Eigen::VectorXd border(n + 1);
    for (Eigen::Index i = 0; i < n + 1; ++i) border(i) = 0.1 * normal(rng);
    Eigen::MatrixXd grown = Eigen::MatrixXd::Zero(n + 1, n + 1);
    grown.topLeftCorner(n, n) = base;
    grown.col(n) = border;
    grown.row(n) = border.transpose();
    grown(n, n) = 1.0 + std::abs(border(n));
    grown = (0.5 * (grown + grown.transpose())).eval();

    gpr::StableBasisND prefix;
    ASSERT_TRUE(prefix.factorizeKernelLapackRrr(base, /*sv_rtol=*/0.0));
    const int solves = prefix.lapackRrrFullSolvesForTesting();
    ASSERT_EQ(solves, 1);
    ASSERT_TRUE(prefix.factorizeKernelLapackRrr(grown, /*sv_rtol=*/0.0));
    EXPECT_EQ(prefix.lapackRrrExtensionsForTesting(), 1);
    EXPECT_EQ(prefix.lapackRrrFullSolvesForTesting(), solves);

    gpr::StableBasisND fresh;
    ASSERT_TRUE(fresh.factorizeKernelLapackRrr(grown, /*sv_rtol=*/0.0));
    ASSERT_EQ(prefix.rank(), fresh.rank());
    ASSERT_EQ(prefix.rank(), n + 1);
    const double scale = grown.cwiseAbs().maxCoeff();
    const double tol = 1024.0 * std::sqrt(static_cast<double>(n + 1)) *
                       gpr::linalg::symmetricBackwardError(n + 1, scale);
    const double sv_diff =
        (prefix.singularValues() - fresh.singularValues()).cwiseAbs().maxCoeff();
    const Eigen::MatrixXd prefix_proj =
        prefix.leftSingularVectors() * prefix.leftSingularVectors().transpose();
    const Eigen::MatrixXd fresh_proj =
        fresh.leftSingularVectors() * fresh.leftSingularVectors().transpose();
    const double proj_diff = (prefix_proj - fresh_proj).norm();
    EXPECT_LE(sv_diff, tol) << sv_diff << " tol " << tol;
    EXPECT_LE(proj_diff, tol) << proj_diff << " tol " << tol;
}

namespace {
// Forwards every oracle to the model and counts what the optimizer asked
// for. With kHessianVector false the holder has no NLML Hessian-vector
// product, which is the holder develop's SCG saw; with refuse_after >= 0
// the product fails from that call on.
template <bool kHessianVector>
struct CountingNlml {
    gpr::GaussianProcessRegression* model = nullptr;
    int evaluations = 0;
    int evaluations_after_refusal = 0;
    int directional_calls = 0;
    int hessian_vector_calls = 0;
    int hessian_vector_attempts = 0;
    int refuse_after = -1;
    bool refused = false;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const gpr::EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y,
                                   gpr::EnergyAndGradient& eg)
    {
        ++evaluations;
        if (refused) ++evaluations_after_refusal;
        model->evaluateEnergyAndGradient(w, x, x_ind, y, eg);
    }
    bool evaluateDirectionalCurvature(const Eigen::VectorXd& x_ind,
                                      const gpr::EigenMatrix& x,
                                      const Eigen::VectorXd& y,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        ++directional_calls;
        return model->evaluateDirectionalCurvature(x_ind, x, y, direction,
                                                   curvature);
    }
    [[nodiscard]] bool exactNlmlHessianVectorAvailable() const
        requires kHessianVector
    {
        return model->exactNlmlHessianVectorAvailable();
    }
    bool evaluateNlmlHessianVector(const Eigen::VectorXd& x_ind,
                                   const gpr::EigenMatrix& x,
                                   const Eigen::VectorXd& y,
                                   const Eigen::VectorXd& direction,
                                   Eigen::VectorXd& product)
        requires kHessianVector
    {
        ++hessian_vector_attempts;
        if (refuse_after >= 0 && hessian_vector_calls >= refuse_after) {
            refused = true;
            return false;
        }
        ++hessian_vector_calls;
        return model->evaluateNlmlHessianVector(x_ind, x, y, direction,
                                                product);
    }
};

template <typename Optimizer, bool kHessianVector>
void runCountingScg(Optimizer& optimizer, ScgFixtureData& data,
                    CountingNlml<kHessianVector>& holder,
                    gpr::ScgCurvatureMode mode)
{
    holder.model = &data.model;
    data.settings.curvature_mode = mode;
    data.settings.common.tolerance_func = 1e-8;
    data.settings.common.tolerance_sol = 1e-8;
    optimizer.setAlgorithmSettings(data.settings);
    optimizer.optimize(data.x, data.x_ind, data.y, data.w,
                       &CountingNlml<kHessianVector>::evaluateEnergyAndGradient,
                       holder, 0.0);
}

template <typename Optimizer>
void expectDefaultModesIgnoreTheNlmlProduct()
{
    for (const auto mode: {gpr::ScgCurvatureMode::EXACT,
                           gpr::ScgCurvatureMode::FINITE_DIFFERENCE}) {
        SCOPED_TRACE(mode == gpr::ScgCurvatureMode::EXACT
                         ? "exact"
                         : "finite_difference");
        ScgFixtureData with_product;
        ScgFixtureData without_product;
        setupScgFixture(with_product);
        setupScgFixture(without_product);
        CountingNlml<true> offered;
        CountingNlml<false> absent;
        Optimizer first;
        Optimizer second;
        runCountingScg(first, with_product, offered, mode);
        runCountingScg(second, without_product, absent, mode);

        EXPECT_EQ(offered.hessian_vector_calls, 0);
        EXPECT_EQ(first.failedOptim, second.failedOptim);
        EXPECT_EQ(first.completedIterations, second.completedIterations);
        EXPECT_EQ(offered.evaluations, absent.evaluations);
        EXPECT_EQ(offered.directional_calls, absent.directional_calls);
        ASSERT_EQ(with_product.w.size(), without_product.w.size());
        for (Eigen::Index i = 0; i < with_product.w.size(); ++i) {
            EXPECT_EQ(with_product.w(i), without_product.w(i))
                << "component " << i;
        }
    }
}
}  // namespace

TEST_F(SCGTest, DefaultCurvatureModesIgnoreTheNlmlProduct)
{
    // exact and finite_difference are develop's modes: a holder that offers
    // the NLML Hessian-vector product must see the same calls and reach the
    // same bits as one that does not.
    expectDefaultModesIgnoreTheNlmlProduct<funcmin::SCG>();
}

TEST_F(SCGTest, NlmlHessianVectorModeTakesEveryCurvatureFromTheProduct)
{
    ScgFixtureData exact_data;
    setupScgFixture(exact_data);
    CountingNlml<true> exact_holder;
    funcmin::SCG exact_scg;
    runCountingScg(exact_scg, exact_data, exact_holder,
                   gpr::ScgCurvatureMode::EXACT);
    ASSERT_FALSE(exact_scg.failedOptim);

    ScgFixtureData data;
    setupScgFixture(data);
    CountingNlml<true> holder;
    funcmin::SCG product_scg;
    runCountingScg(product_scg, data, holder,
                   gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR);
    ASSERT_FALSE(product_scg.failedOptim) << product_scg.stopReason;
    EXPECT_GT(holder.hessian_vector_calls, 0);
    EXPECT_EQ(holder.directional_calls, 0);
    // One evaluation at the start and one per trial step: no curvature
    // probe evaluates the objective.
    EXPECT_LE(holder.evaluations, 1 + product_scg.completedIterations +
                                      holder.hessian_vector_calls);
    EXPECT_LT(holder.evaluations, 1 + 2 * holder.hessian_vector_calls);
    ASSERT_EQ(data.w.size(), exact_data.w.size());
    for (Eigen::Index i = 0; i < data.w.size(); ++i) {
        EXPECT_NEAR(data.w(i), exact_data.w(i), kRgminExactFinalTol)
            << "component " << i;
    }
}

namespace {
// nlml_hessian_vector without the product runs as finite_difference: same
// calls, same bits, the fallback flagged, the product never asked for.
template <typename Optimizer>
void expectMissingProductRunsAsFiniteDifference()
{
    {
        SCOPED_TRACE("holder without the product");
        ScgFixtureData requested_data;
        ScgFixtureData finite_data;
        setupScgFixture(requested_data);
        setupScgFixture(finite_data);
        CountingNlml<false> requested_holder;
        CountingNlml<false> finite_holder;
        Optimizer requested;
        Optimizer finite;
        runCountingScg(requested, requested_data, requested_holder,
                       gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR);
        runCountingScg(finite, finite_data, finite_holder,
                       gpr::ScgCurvatureMode::FINITE_DIFFERENCE);
        EXPECT_TRUE(requested.hessianVectorFallback);
        EXPECT_FALSE(finite.hessianVectorFallback);
        EXPECT_FALSE(requested.failedOptim);
        EXPECT_EQ(requested.completedIterations, finite.completedIterations);
        EXPECT_EQ(requested_holder.evaluations, finite_holder.evaluations);
        for (Eigen::Index i = 0; i < requested_data.w.size(); ++i)
            EXPECT_EQ(requested_data.w(i), finite_data.w(i))
                << "component " << i;
    }
    {
        SCOPED_TRACE("leave-one-out objective");
        ScgFixtureData requested_data;
        ScgFixtureData finite_data;
        setupScgFixture(requested_data);
        setupScgFixture(finite_data);
        for (auto* data: {&requested_data, &finite_data}) {
            data->model.setHyperparameterObjectiveMode(
                gpr::HyperparameterObjectiveMode::LOO);
        }
        CountingNlml<true> requested_holder;
        CountingNlml<true> finite_holder;
        Optimizer requested;
        Optimizer finite;
        runCountingScg(requested, requested_data, requested_holder,
                       gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR);
        runCountingScg(finite, finite_data, finite_holder,
                       gpr::ScgCurvatureMode::FINITE_DIFFERENCE);
        EXPECT_TRUE(requested.hessianVectorFallback);
        EXPECT_EQ(requested_holder.hessian_vector_attempts, 0);
        EXPECT_EQ(requested.failedOptim, finite.failedOptim);
        EXPECT_EQ(requested.completedIterations, finite.completedIterations);
        EXPECT_EQ(requested_holder.evaluations, finite_holder.evaluations);
        for (Eigen::Index i = 0; i < requested_data.w.size(); ++i)
            EXPECT_EQ(requested_data.w(i), finite_data.w(i))
                << "component " << i;
    }
}

// A product that fails mid-fit is not retried: the remaining curvatures come
// from the finite-difference probe, and the fit still reaches the minimum.
template <typename Optimizer>
void expectFailedProductSwitchesToFiniteDifference()
{
    ScgFixtureData reference_data;
    setupScgFixture(reference_data);
    CountingNlml<true> reference_holder;
    Optimizer reference;
    runCountingScg(reference, reference_data, reference_holder,
                   gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR);
    ASSERT_FALSE(reference.failedOptim);
    ASSERT_FALSE(reference.hessianVectorFallback);
    ASSERT_GT(reference_holder.hessian_vector_calls, 3);

    ScgFixtureData data;
    setupScgFixture(data);
    CountingNlml<true> holder;
    holder.refuse_after = 2;
    Optimizer optimizer;
    runCountingScg(optimizer, data, holder,
                   gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR);
    ASSERT_TRUE(holder.refused);
    EXPECT_TRUE(optimizer.hessianVectorFallback);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(holder.hessian_vector_calls, 2);
    EXPECT_EQ(holder.hessian_vector_attempts, 3);
    // Later curvatures come from the probe, which evaluates the objective.
    EXPECT_GT(holder.evaluations_after_refusal, 0);
    for (Eigen::Index i = 0; i < data.w.size(); ++i) {
        EXPECT_NEAR(data.w(i), reference_data.w(i), kRgminExactFinalTol)
            << "component " << i;
    }
}
}  // namespace

TEST_F(SCGTest, NlmlHessianVectorModeRunsAsFiniteDifferenceWithoutTheProduct)
{
    expectMissingProductRunsAsFiniteDifference<funcmin::SCG>();
}

TEST_F(SCGTest, NlmlHessianVectorModeSwitchesToFiniteDifferenceOnAFailedProduct)
{
    expectFailedProductSwitchesToFiniteDifference<funcmin::SCG>();
}

#ifdef USE_RGMIN
TEST_F(SCGTest, RgminDefaultCurvatureModesIgnoreTheNlmlProduct)
{
    expectDefaultModesIgnoreTheNlmlProduct<funcmin::RgminScg>();
}

TEST_F(SCGTest, RgminNlmlHessianVectorModeTakesEveryCurvatureFromTheProduct)
{
    ScgFixtureData tree_data;
    setupScgFixture(tree_data);
    CountingNlml<true> tree_holder;
    funcmin::SCG tree_scg;
    runCountingScg(tree_scg, tree_data, tree_holder,
                   gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR);
    ASSERT_FALSE(tree_scg.failedOptim) << tree_scg.stopReason;

    ScgFixtureData data;
    setupScgFixture(data);
    CountingNlml<true> holder;
    funcmin::RgminScg rgmin_scg;
    runCountingScg(rgmin_scg, data, holder,
                   gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR);
    ASSERT_FALSE(rgmin_scg.failedOptim);
    EXPECT_GT(holder.hessian_vector_calls, 0);
    EXPECT_EQ(holder.directional_calls, 0);
    EXPECT_LT(holder.evaluations, 1 + 2 * holder.hessian_vector_calls);
    for (Eigen::Index i = 0; i < data.w.size(); ++i) {
        EXPECT_NEAR(data.w(i), tree_data.w(i), kRgminExactFinalTol)
            << "component " << i;
    }
}

TEST_F(SCGTest,
       RgminNlmlHessianVectorModeRunsAsFiniteDifferenceWithoutTheProduct)
{
    expectMissingProductRunsAsFiniteDifference<funcmin::RgminScg>();
}

TEST_F(SCGTest,
       RgminNlmlHessianVectorModeSwitchesToFiniteDifferenceOnAFailedProduct)
{
    // rgmin takes the curvature from its own gradient probe once the
    // callback answers RGMIN_UNAVAILABLE, the finite_difference path.
    expectFailedProductSwitchesToFiniteDifference<funcmin::RgminScg>();
}
#endif

TEST_F(SCGTest, StationarityScaleUsesTheNlmlProductOnlyWhenRequested)
{
    // Default: the same-objective secant (model 5). nlml_hessian_vector:
    // the exact step |g|^3 / g^T H g along the gradient (model 6), checked
    // against the scalar curvature oracle.
    ScgFixtureData secant;
    setupScgFixture(secant);
    secant.model.setDisableOutputNormalization(true);
    secant.model.setObjectiveStationaritySkipThreshold(
        std::numeric_limits<double>::max());
    double secant_shift = std::numeric_limits<double>::infinity();
    ASSERT_TRUE(secant.model.refreshFullDataPosteriorIfObjectiveStationary(
        makeTwoPointObservation(secant.x, secant.y), &secant_shift));
    EXPECT_EQ(secant.model.lastStationarityModel(), 5);

    gpr::InputParameters parameters;
    parameters.curvature_mode.value = "nlml_hessian_vector";
    ScgFixtureData data;
    setupScgFixture(data, parameters);
    data.model.setDisableOutputNormalization(true);
    ASSERT_TRUE(data.model.nlmlHessianVectorCurvatureRequested());
    data.model.setObjectiveStationaritySkipThreshold(
        std::numeric_limits<double>::max());
    const Eigen::VectorXd theta =
        data.model.getSexpAtCovarianceFunction().combineParameters();
    double shift = std::numeric_limits<double>::infinity();
    ASSERT_TRUE(data.model.refreshFullDataPosteriorIfObjectiveStationary(
        makeTwoPointObservation(data.x, data.y), &shift));
    EXPECT_EQ(data.model.lastStationarityModel(), 6);

    ScgFixtureData reference;
    setupScgFixture(reference);
    reference.model.setDisableOutputNormalization(true);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient eg(energy, gradient);
    reference.model.evaluateEnergyAndGradient(theta, reference.x,
                                              reference.x_ind, reference.y, eg);
    ASSERT_TRUE(gradient.allFinite());
    double curvature = 0.0;
    ASSERT_TRUE(reference.model.evaluateDirectionalCurvature(
        reference.x_ind, reference.x, reference.y, gradient, curvature));
    ASSERT_GT(curvature, 0.0);
    const double expected = std::pow(gradient.norm(), 3) / curvature;
    EXPECT_NEAR(shift, expected, 1e-9 * expected);
    EXPECT_NE(shift, secant_shift);
}

} /* namespace tests */
} /* namespace gpr */
