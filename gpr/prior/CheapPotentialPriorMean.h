// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Kennedy--O'Hagan delta-learning mean backed by an existing potential.
// The GP models oracle - rho * cheap; prediction restores rho * cheap.

#ifndef GPR_PRIOR_CHEAP_POTENTIAL_PRIOR_MEAN_H_
#define GPR_PRIOR_CHEAP_POTENTIAL_PRIOR_MEAN_H_

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../structures/Structures.h"
#include "../potentials/PotentialWrapper.h"
#include "PriorMeanHessian.h"

namespace gpr {
namespace priors {

struct CheapPotentialPriorMeanEvaluation {
    double energy = 0.0;
    Eigen::RowVectorXd gradient;
};

class CheapPotentialPriorMean {
public:
    /// The default displacement of a normalized Cartesian direction, in
    /// Angstrom, used for the central force difference when no analytic
    /// engine Hessian-vector product is available.
    static constexpr double kDefaultFiniteDifferenceStep = 1.0e-4;

    CheapPotentialPriorMean(
        const AtomsConfiguration& atoms_config,
        std::shared_ptr<pot::PotentialWrapper> potential, double rho = 1.0,
        bool fixed_rho = false,
        double finite_difference_step = kDefaultFiniteDifferenceStep)
        : potential_(std::move(potential)),
          rho_(rho),
          fixed_rho_(fixed_rho),
          finite_difference_step_(finite_difference_step)
    {
        if (!potential_)
            throw std::invalid_argument(
                "cheap-potential prior requires an available potential");
        if (!std::isfinite(rho_))
            throw std::invalid_argument("cheap-potential rho must be finite");
        if (!(finite_difference_step_ > 0.0) ||
            !std::isfinite(finite_difference_step_))
            throw std::invalid_argument(
                "cheap-potential Hessian finite-difference step must be "
                "positive and finite");

        const Eigen::Index atoms = atoms_config.atomicNrs.size();
        atomic_numbers_.resize(static_cast<std::size_t>(atoms));
        reference_positions_.assign(static_cast<std::size_t>(3 * atoms), 0.0);
        std::copy(std::begin(atoms_config.cell), std::end(atoms_config.cell),
                  cell_.begin());
        const bool has_reference = atoms_config.positions.size() ==
                                   static_cast<Eigen::Index>(3 * atoms);
        const bool has_flags = atoms_config.is_frozen.size() == atoms;
        if (has_flags && !has_reference) {
            for (Eigen::Index atom = 0; atom < atoms; ++atom)
                if (*(atoms_config.is_frozen.data() + atom) == FROZEN_ATOM)
                    throw std::invalid_argument(
                        "cheap-potential prior requires reference positions "
                        "for frozen atoms");
        }
        for (Eigen::Index atom = 0; atom < atoms; ++atom) {
            atomic_numbers_[static_cast<std::size_t>(atom)] =
                *(atoms_config.atomicNrs.data() + atom);
            if (has_reference)
                for (Eigen::Index component = 0; component < 3; ++component)
                    reference_positions_[static_cast<std::size_t>(3 * atom +
                                                                  component)] =
                        *(atoms_config.positions.data() + 3 * atom + component);
            if (!has_flags ||
                *(atoms_config.is_frozen.data() + atom) == MOVING_ATOM)
                moving_atoms_.push_back(atom);
        }
    }

    [[nodiscard]] bool active() const noexcept
    {
        return potential_ && !moving_atoms_.empty();
    }
    [[nodiscard]] double rho() const noexcept
    {
        return rho_;
    }
    [[nodiscard]] bool fixedRho() const noexcept
    {
        return fixed_rho_;
    }
    void setRho(double rho)
    {
        if (!std::isfinite(rho))
            throw std::invalid_argument("cheap-potential rho must be finite");
        rho_ = rho;
    }
    [[nodiscard]] double finiteDifferenceStep() const noexcept
    {
        return finite_difference_step_;
    }
    [[nodiscard]] bool usesAnalyticHessianAction() const noexcept
    {
        return potential_ && potential_->hasHessianVector();
    }

    /// Fit the Kennedy--O'Hagan scale in the same joint energy/gradient row
    /// layout used by the GP likelihood. A fixed-rho prior is unchanged.
    void fitRho(const Observation& observation)
    {
        if (fixed_rho_ || !active()) return;
        if (observation.R.rows() == 0) return;
        const bool energy_rows = observation.E.rows() == observation.R.rows() &&
                                 observation.E.cols() >= 1;
        const bool energy_columns =
            observation.E.rows() == 1 &&
            observation.E.cols() == observation.R.rows();
        if ((!energy_rows && !energy_columns) ||
            observation.R.rows() != observation.G.rows() ||
            observation.R.cols() != coordinates() ||
            observation.G.cols() != coordinates())
            throw std::invalid_argument(
                "cheap-potential rho fit requires matching E/G/R rows");
        const auto oracle_energy = [&](Eigen::Index row) {
            return energy_rows ? observation.E(row, 0) : observation.E(0, row);
        };

        std::vector<CheapPotentialPriorMeanEvaluation> cheap;
        cheap.reserve(static_cast<std::size_t>(observation.R.rows()));
        double cheap_energy_mean = 0.0;
        double oracle_energy_mean = 0.0;
        for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
            cheap.push_back(evaluateRaw(observation.R.row(row)));
            cheap_energy_mean += cheap.back().energy;
            oracle_energy_mean += oracle_energy(row);
        }
        const double count = static_cast<double>(observation.R.rows());
        cheap_energy_mean /= count;
        oracle_energy_mean /= count;

        // The GP fits a constant energy mean, so profile that intercept out
        // of the energy rows. Gradients have no additive offset.
        double numerator = 0.0;
        double denominator = 0.0;
        for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
            const auto& value = cheap[static_cast<std::size_t>(row)];
            const double centered_cheap = value.energy - cheap_energy_mean;
            numerator +=
                centered_cheap * (oracle_energy(row) - oracle_energy_mean);
            denominator += centered_cheap * centered_cheap;
            numerator += value.gradient.dot(observation.G.row(row));
            denominator += value.gradient.squaredNorm();
        }
        if (!std::isfinite(numerator) || !std::isfinite(denominator))
            throw std::runtime_error(
                "cheap-potential rho fit produced a non-finite statistic");
        if (!(denominator > std::numeric_limits<double>::epsilon())) return;
        rho_ = numerator / denominator;
        if (!std::isfinite(rho_))
            throw std::runtime_error(
                "fitted cheap-potential rho is not finite");
    }

    template <typename Derived>
    [[nodiscard]] double energy(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        return rho_ * evaluateRaw(positions).energy;
    }

    template <typename Derived>
    [[nodiscard]] CheapPotentialPriorMeanEvaluation evaluate(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        auto result = evaluateRaw(positions);
        result.energy *= rho_;
        result.gradient *= rho_;
        return result;
    }

    template <typename Derived>
    [[nodiscard]] Eigen::MatrixXd hessianAction(
        const Eigen::MatrixBase<Derived>& positions,
        const Eigen::MatrixXd& directions) const
    {
        if (positions.size() != coordinates() ||
            directions.rows() != coordinates())
            throw std::invalid_argument(
                "cheap-potential Hessian action dimension mismatch");
        Eigen::MatrixXd result =
            Eigen::MatrixXd::Zero(directions.rows(), directions.cols());
        if (directions.cols() == 0) return result;

        const std::vector<double> full = fullPositions(positions);
        if (potential_->hasHessianVector()) {
            std::vector<double> full_direction(reference_positions_.size(),
                                               0.0);
            std::vector<double> full_action(reference_positions_.size(), 0.0);
            for (Eigen::Index column = 0; column < directions.cols();
                 ++column) {
                if (!directions.col(column).allFinite())
                    throw std::invalid_argument(
                        "cheap-potential Hessian direction must be finite");
                if (directions.col(column).isZero(0.0)) continue;
                scatterMoving(directions.col(column), full_direction);
                potential_->hessianVectorUncounted(
                    static_cast<long>(atomic_numbers_.size()), full.data(),
                    atomic_numbers_.data(), full_direction.data(),
                    full_action.data(), cell_.data());
                Eigen::VectorXd moving_action(coordinates());
                gatherMoving(full_action, moving_action);
                result.col(column) = moving_action;
            }
            return rho_ * result;
        }

        for (Eigen::Index column = 0; column < directions.cols(); ++column) {
            if (!directions.col(column).allFinite())
                throw std::invalid_argument(
                    "cheap-potential Hessian direction must be finite");
            const double norm = directions.col(column).norm();
            if (norm == 0.0) continue;
            if (!std::isfinite(norm))
                throw std::invalid_argument(
                    "cheap-potential Hessian direction norm must be finite");
            const Eigen::VectorXd unit = directions.col(column) / norm;
            Eigen::RowVectorXd plus = positions;
            Eigen::RowVectorXd minus = positions;
            plus += finite_difference_step_ * unit.transpose();
            minus -= finite_difference_step_ * unit.transpose();
            const auto plus_eval = evaluateRaw(plus);
            const auto minus_eval = evaluateRaw(minus);
            result.col(column) =
                ((plus_eval.gradient - minus_eval.gradient).transpose() /
                 (2.0 * finite_difference_step_)) *
                norm;
        }
        return rho_ * result;
    }

    template <typename Derived>
    [[nodiscard]] PriorHessianAction prepareHessianAction(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        const Eigen::RowVectorXd point = positions;
        const CheapPotentialPriorMean prior = *this;
        return [prior, point](const Eigen::MatrixXd& directions) {
            return prior.hessianAction(point, directions);
        };
    }

    void subtractFromTargets(const Coord& positions, Eigen::Index energy_count,
                             Eigen::VectorXd& targets) const
    {
        if (!active())
            throw std::logic_error("cheap-potential prior is unavailable");
        if (positions.rows() != energy_count ||
            positions.cols() != coordinates() ||
            targets.size() < energy_count + positions.rows() * positions.cols())
            throw std::invalid_argument(
                "cheap-potential target layout does not match coordinates");
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            const auto cheap = evaluate(positions.row(row));
            targets(row) -= cheap.energy;
            for (Eigen::Index component = 0; component < positions.cols();
                 ++component)
                targets(energy_count + row + component * positions.rows()) -=
                    cheap.gradient(component);
        }
    }

    void addToObservation(Observation& observation) const
    {
        if (!active())
            throw std::logic_error("cheap-potential prior is unavailable");
        const bool energy_rows = observation.E.rows() == observation.R.rows() &&
                                 observation.E.cols() >= 1;
        const bool energy_columns =
            observation.E.rows() == 1 &&
            observation.E.cols() == observation.R.rows();
        if ((!energy_rows && !energy_columns) ||
            observation.G.rows() != observation.R.rows() ||
            observation.G.cols() != observation.R.cols() ||
            observation.R.cols() != coordinates())
            throw std::invalid_argument(
                "cheap-potential observation layout does not match "
                "coordinates");
        for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
            const auto cheap = evaluate(observation.R.row(row));
            if (energy_rows)
                observation.E(row, 0) += cheap.energy;
            else
                observation.E(0, row) += cheap.energy;
            observation.G.row(row) += cheap.gradient;
        }
    }

private:
    [[nodiscard]] Eigen::Index coordinates() const noexcept
    {
        return 3 * static_cast<Eigen::Index>(moving_atoms_.size());
    }

    template <typename Derived>
    [[nodiscard]] std::vector<double> fullPositions(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        if (positions.size() != coordinates())
            throw std::invalid_argument(
                "cheap-potential prior coordinate dimension mismatch");
        std::vector<double> full = reference_positions_;
        for (std::size_t moving = 0; moving < moving_atoms_.size(); ++moving)
            for (Eigen::Index component = 0; component < 3; ++component)
                full[static_cast<std::size_t>(3 * moving_atoms_[moving] +
                                              component)] =
                    positions(static_cast<Eigen::Index>(3 * moving) +
                              component);
        return full;
    }

    template <typename Derived>
    void scatterMoving(const Eigen::MatrixBase<Derived>& moving,
                       std::vector<double>& full) const
    {
        std::fill(full.begin(), full.end(), 0.0);
        for (std::size_t atom = 0; atom < moving_atoms_.size(); ++atom)
            for (Eigen::Index component = 0; component < 3; ++component)
                full[static_cast<std::size_t>(3 * moving_atoms_[atom] +
                                              component)] =
                    moving(static_cast<Eigen::Index>(3 * atom) + component);
    }

    template <typename Derived>
    void gatherMoving(const std::vector<double>& full,
                      Eigen::MatrixBase<Derived>& moving) const
    {
        for (std::size_t atom = 0; atom < moving_atoms_.size(); ++atom)
            for (Eigen::Index component = 0; component < 3; ++component)
                moving(static_cast<Eigen::Index>(3 * atom) + component) =
                    full[static_cast<std::size_t>(3 * moving_atoms_[atom] +
                                                  component)];
    }

    template <typename Derived>
    [[nodiscard]] CheapPotentialPriorMeanEvaluation evaluateRaw(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        if (!active())
            throw std::logic_error("cheap-potential prior is unavailable");
        std::vector<double> full = fullPositions(positions);
        std::vector<double> forces(reference_positions_.size(), 0.0);
        double energy = 0.0;
        potential_->forceUncounted(static_cast<long>(atomic_numbers_.size()),
                                   full.data(), atomic_numbers_.data(),
                                   forces.data(), &energy, cell_.data());
        CheapPotentialPriorMeanEvaluation result;
        result.energy = energy;
        result.gradient = Eigen::RowVectorXd::Zero(coordinates());
        for (std::size_t atom = 0; atom < moving_atoms_.size(); ++atom)
            for (Eigen::Index component = 0; component < 3; ++component)
                result.gradient(static_cast<Eigen::Index>(3 * atom) +
                                component) =
                    -forces[static_cast<std::size_t>(3 * moving_atoms_[atom] +
                                                     component)];
        if (!std::isfinite(result.energy) || !result.gradient.allFinite())
            throw std::runtime_error(
                "cheap-potential prior returned a non-finite value");
        return result;
    }

    std::shared_ptr<pot::PotentialWrapper> potential_;
    std::vector<int> atomic_numbers_;
    std::vector<Eigen::Index> moving_atoms_;
    std::vector<double> reference_positions_;
    std::array<double, 9> cell_{};
    double rho_ = 1.0;
    bool fixed_rho_ = false;
    double finite_difference_step_ = kDefaultFiniteDifferenceStep;
};

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_CHEAP_POTENTIAL_PRIOR_MEAN_H_
