// ADAM.inl (Final Version)
#ifndef ADAM_inl
#define ADAM_inl

#include <cmath>
#include <limits>
#include <iostream> // For debugging if needed

#include "../../managers/io//LogManager.h"
#include "../../structures/Structures.h"

namespace funcmin {

inline void ADAM::setAlgorithmSettings(
    const gpr::OptimizationAlgorithmSettings& _settings)
{
    settings = _settings;
}

template <typename ClassName, typename FuncName>
void ADAM::optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder)
{
    gpr::Index_t nparams = (gpr::Index_t)w.rows();
    gpr::io::LogManager log_man;

    Eigen::VectorXd m = Eigen::VectorXd::Zero(nparams);
    Eigen::VectorXd v = Eigen::VectorXd::Zero(nparams);
    Eigen::VectorXd g(nparams);

    double current_energy = 0.0;
    double last_energy = std::numeric_limits<double>::max();

    // Use a local variable for the learning rate so we can decay it
    double current_lr = settings.learning_rate;

    this->failedOptim = true;

    if (settings.report_level >= 1) log_man << "\n";

    for (gpr::Index_t t = 1; t <= settings.max_iter; ++t) {

        gpr::EnergyAndGradient energy_and_gradient;
        energy_and_gradient.energy = &current_energy;
        energy_and_gradient.gradient = &g;
        (holder.*func_to_min)(w, x, x_ind, y, energy_and_gradient);

        if (g.array().isNaN().any() || std::isnan(current_energy)) {
            if (settings.report_level >= 1)
                log_man << "ADAM Error: NaN encountered. Stopping.\n";
            return;
        }

        // Standard ADAM update rule for MINIMIZATION
        m = settings.beta1 * m + (1.0 - settings.beta1) * g;
        v = settings.beta2 * v + (1.0 - settings.beta2) * g.array().square().matrix();

        double beta1_t = std::pow(settings.beta1, t);
        double beta2_t = std::pow(settings.beta2, t);
        Eigen::VectorXd m_hat = m / (1.0 - beta1_t);
        Eigen::VectorXd v_hat = v / (1.0 - beta2_t);

        Eigen::VectorXd w_update = (current_lr * m_hat.array() / (v_hat.array().sqrt() + settings.epsilon)).matrix();

        // Standard ADDITIVE update for MINIMIZATION
        w -= w_update;

        // Apply learning rate decay for the next iteration
        current_lr *= settings.learning_rate_decay;

        if (settings.report_level >= 2 && (t % 10 == 0 || t == 1)) {
            log_man << " ADAM iteration: " << t
                    << ", Energy: " << current_energy
                    << ", Update norm: " << w_update.norm()
                    << ", LR: " << current_lr << "\n";
        }

        if (w_update.norm() < settings.tolerance_sol) {
            if (settings.report_level >= 1)
                log_man << "ADAM Converged: Parameter change below tolerance.\n";
            this->failedOptim = false;
            break;
        }

        if (t > 1 && std::abs(last_energy - current_energy) < settings.tolerance_func) {
            if (settings.report_level >= 1)
                log_man << "ADAM Converged: Function value change below tolerance.\n";
            this->failedOptim = false;
            break;
        }

        last_energy = current_energy;
    }

    if (this->failedOptim && settings.report_level >= 1) {
        log_man << "ADAM Warning: Maximum number of iterations has been exceeded.\n";
    }

    if (settings.report_level >= 1) log_man << "\n";
}

} /* namespace funcmin */

#endif /* ADAM_inl */
