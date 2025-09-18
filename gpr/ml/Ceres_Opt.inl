#include <ceres/ceres.h>

#include <vector>

namespace funcmin {

// This "bridge" class is now correctly derived from the general
// ceres::CostFunction
template <typename ClassName, typename FuncName>
class GprCostFunction : public ceres::CostFunction {
public:
    GprCostFunction(const gpr::EigenMatrix& x_data,
                    const Eigen::VectorXd& x_ind_data,
                    const Eigen::VectorXd& y_data, FuncName func,
                    ClassName& gpr_instance)
        : x_(x_data),
          x_ind_(x_ind_data),
          y_(y_data),
          func_to_min_(func),
          holder_(gpr_instance)
    {
        // When using the general base class, we manually define the dimensions.
        const int n_vars = holder_.sexpat_cov_func->combineParameters().size();
        mutable_parameter_block_sizes()->push_back(n_vars);
        set_num_residuals(
            1);  // Our objective function is a single scalar value.
    }

    virtual ~GprCostFunction() { }

    virtual bool Evaluate(double const* const* parameters, double* residuals,
                          double** jacobians) const
    {
        // Map the raw C-style array from Ceres to a safe Eigen vector.
        const int n_vars = parameter_block_sizes()[0];
        Eigen::Map<const Eigen::VectorXd> w_current(parameters[0], n_vars);

        gpr::EnergyAndGradient eg;
        eg.energy = &residuals[0];  // Point to Ceres' residual output

        if (jacobians != nullptr && jacobians[0] != nullptr) {
            // Create a temporary Eigen vector for the gradient output.
            Eigen::VectorXd grad_for_output(n_vars);
            eg.gradient = &grad_for_output;

            // Call your function, which fills residuals[0] (energy) and
            // grad_for_output (gradient).
            (holder_.*func_to_min_)(w_current, x_, x_ind_, y_, eg);

            // *** THE ROBUST FIX ***
            // Get the computed energy value for this step.
            const double energy = residuals[0];

            // Correct the sign of the Jacobian based on the sign of the energy.
            // This ensures the effective gradient (E * Jacobian) always points
            // in the correct direction for minimization.
            const double sign_correction = (energy < 0.0) ? -1.0 : 1.0;

            Eigen::Map<Eigen::VectorXd>(jacobians[0], n_vars) =
                sign_correction * grad_for_output;

        } else {
            // Gradient is not requested, just calculate the energy.
            Eigen::VectorXd grad_dummy;
            eg.gradient = &grad_dummy;
            (holder_.*func_to_min_)(w_current, x_, x_ind_, y_, eg);
        }

        return std::isfinite(residuals[0]);
    }

private:
    const gpr::EigenMatrix& x_;
    const Eigen::VectorXd& x_ind_;
    const Eigen::VectorXd& y_;
    FuncName func_to_min_;
    ClassName& holder_;
};

template <typename ClassName, typename FuncName>
void Ceres_Opt::optimize(const gpr::EigenMatrix& x_data,
                         const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
                         Eigen::VectorXd& w, FuncName func_to_min,
                         ClassName& holder)
{
    const int n_vars = w.size();
    this->failedOptim = true;
    if (n_vars == 0) {
        this->failedOptim = false;
        return;
    }

    // The rest of this function is now correct because we fixed the
    // CostFunction above.
    Eigen::VectorXd lower_bounds(n_vars);
    Eigen::VectorXd upper_bounds(n_vars);
    for (int i = 0; i < n_vars; ++i) {
        lower_bounds(i) = std::log(0.4);
        upper_bounds(i) = std::log(3.0);
    }
    upper_bounds(0) = std::log(1.5);

    ceres::Problem problem;
    ceres::CostFunction* cost_function =
        new GprCostFunction<ClassName, FuncName>(x_data, x_ind, y, func_to_min,
                                                 holder);
    problem.AddResidualBlock(cost_function, new ceres::TrivialLoss(), w.data());

    for (int i = 0; i < n_vars; ++i) {
        problem.SetParameterLowerBound(w.data(), i, lower_bounds(i));
        problem.SetParameterUpperBound(w.data(), i, upper_bounds(i));
    }

    ceres::Solver::Options options;
    options.max_num_iterations = settings.max_iter;
    options.function_tolerance = settings.tolerance_func;
    options.gradient_tolerance = settings.tolerance_sol;
    options.linear_solver_type = ceres::DENSE_QR;
    options.line_search_direction_type = ceres::LBFGS;
    options.minimizer_progress_to_stdout = (settings.report_level >= 2);

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    if (summary.IsSolutionUsable()) {
        this->failedOptim = false;
    }
}

inline void Ceres_Opt::setAlgorithmSettings(
    const gpr::OptimizationAlgorithmSettings& _settings)
{
    settings = _settings;
}

}  // namespace funcmin
