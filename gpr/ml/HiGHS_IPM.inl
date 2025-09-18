#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace funcmin {

template <typename ClassName, typename FuncName>
void HiGHS_IPM::optimize(const gpr::EigenMatrix& x_data,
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

    Eigen::VectorXd lower_bounds(n_vars);
    Eigen::VectorXd upper_bounds(n_vars);
    for (int i = 0; i < n_vars; ++i) {
        lower_bounds(i) = std::log(1e-6);
        upper_bounds(i) = std::log(8.0);
    }
    upper_bounds(0) = std::log(3.0);

    Eigen::MatrixXd B = Eigen::MatrixXd::Identity(n_vars, n_vars);
    double f_old;
    Eigen::VectorXd g_old(n_vars);
    gpr::EnergyAndGradient eg;
    eg.energy = &f_old;
    eg.gradient = &g_old;
    (holder.*func_to_min)(w, x_data, x_ind, y, eg);

    for (int iter = 0; iter < settings.max_iter; ++iter) {
        HighsModel qp_model;
        qp_model.lp_.num_col_ = n_vars;
        qp_model.lp_.sense_ = ObjSense::kMinimize;
        Eigen::VectorXd p_lower = lower_bounds - w;
        Eigen::VectorXd p_upper = upper_bounds - w;
        qp_model.lp_.col_lower_.assign(p_lower.data(), p_lower.data() + n_vars);
        qp_model.lp_.col_upper_.assign(p_upper.data(), p_upper.data() + n_vars);
        qp_model.lp_.col_cost_.assign(g_old.data(), g_old.data() + n_vars);

        std::vector<int> q_start(1, 0);
        std::vector<int> q_index;
        std::vector<double> q_value;
        int nonzeros = 0;
        for (int j = 0; j < n_vars; ++j) {
            for (int i = 0; i < n_vars; ++i) {
                if (std::abs(B(i, j)) > 1e-9) {
                    q_index.push_back(i);
                    q_value.push_back(B(i, j));
                    nonzeros++;
                }
            }
            q_start.push_back(nonzeros);
        }
        qp_model.hessian_.dim_ = n_vars;
        qp_model.hessian_.start_ = q_start;
        qp_model.hessian_.index_ = q_index;
        qp_model.hessian_.value_ = q_value;

        Highs highs_qp;
        highs_qp.setOptionValue("output_flag", false);
        highs_qp.passModel(qp_model);
        highs_qp.run();

        if (highs_qp.getModelStatus() != HighsModelStatus::kOptimal ||
            highs_qp.getSolution().col_value.size() < n_vars) {
            if (settings.report_level >= 1)
                printf("SQP Warning: QP subproblem solve failed.\n");
            return;
        }

        const HighsSolution& qp_solution = highs_qp.getSolution();
        Eigen::Map<const Eigen::VectorXd> p(qp_solution.col_value.data(),
                                            n_vars);

        double alpha = 1.0;
        const double c1 = 1e-4;
        Eigen::VectorXd w_new;
        double f_new;
        Eigen::VectorXd g_new(n_vars);

        const double directional_derivative = g_old.dot(p);

        if (directional_derivative >= 0) {
            // The direction is not a descent direction. The Hessian
            // approximation 'B' is likely corrupted.
            if (settings.report_level >= 1)
                printf(
                    "SQP Warning: Non-descent direction produced. Resetting "
                    "Hessian.\n");

            // Reset B to the identity matrix to recover.
            B = Eigen::MatrixXd::Identity(n_vars, n_vars);

            // Recalculate the step for this iteration using the reset B.
            // (This would involve re-solving the QP with the new B)
            // ... or simply continue to the next iteration.
            continue;  // A simple fix is to skip the update and try again.
        }

        while (true) {
            w_new = w + alpha * p;
            eg.energy = &f_new;
            eg.gradient = &g_new;
            (holder.*func_to_min)(w_new, x_data, x_ind, y, eg);

            if (std::isnan(f_new) ||
                f_new > f_old + c1 * alpha * g_old.dot(p)) {
                alpha *= 0.5;
                if (alpha < 1e-8) {
                    this->failedOptim = false;
                    if (settings.report_level >= 2)
                        printf(
                            "SQP converged: line search step size too "
                            "small.\n");
                    return;
                }
            } else {
                break;  // Good step found
            }
        }

        Eigen::VectorXd s = w_new - w;
        Eigen::VectorXd y_grad = g_new - g_old;
        double sy = s.dot(y_grad);
        if (sy > 1e-9) {
            Eigen::VectorXd Bs = B * s;
            B += (y_grad * y_grad.transpose()) / sy -
                 (Bs * Bs.transpose()) / (s.dot(Bs));
        }

        w = w_new;
        f_old = f_new;
        g_old = g_new;

        if (settings.report_level >= 2) {
            printf(
                "SQP Iter: %2d | Obj: %12.6f | Grad Norm: %9.4e | Step Norm: "
                "%9.4e | Alpha: %.4f\n",
                iter, f_old, g_old.norm(), p.norm(), alpha);
        }

        if (p.norm() < settings.tolerance_sol) {
            this->failedOptim = false;
            if (settings.report_level >= 2)
                printf("SQP converged: step norm below tolerance.\n");
            return;
        }
    }

    this->failedOptim = false;
    if (settings.report_level >= 1)
        printf("SQP stopped: maximum iterations reached.\n");
}

inline void HiGHS_IPM::setAlgorithmSettings(
    const gpr::OptimizationAlgorithmSettings& _settings)
{
    settings = _settings;
}

}  // namespace funcmin
