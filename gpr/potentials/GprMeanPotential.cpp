// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "GprMeanPotential.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "gpr/auxiliary/MinImage.h"
#include "gpr/neb/Session.h"
#include "structures/Structures.h"

namespace pot {

GprMeanPotential::GprMeanPotential(gpr::GaussianProcessRegression& model)
    : rgpot::Potential<GprMeanPotential>(rgpot::PotType::UNKNOWN),
      model_(&model)
{
}

GprMeanPotential::GprMeanPotential(
    std::shared_ptr<gpr::GaussianProcessRegression> model)
    : rgpot::Potential<GprMeanPotential>(rgpot::PotType::UNKNOWN)
{
    resetModel(std::move(model));
}

GprMeanPotential::GprMeanPotential(gpr::neb::ActiveLearningSession& session)
    : rgpot::Potential<GprMeanPotential>(rgpot::PotType::UNKNOWN),
      model_(&session.gp),
      session_(&session)
{
}

void GprMeanPotential::resetModel(
    std::shared_ptr<gpr::GaussianProcessRegression> model)
{
    if (!model)
        throw std::invalid_argument("GprMeanPotential::resetModel: null model");
    const bool had_source = model_ != nullptr || session_ != nullptr;
    const std::uint64_t previous = surfaceEpoch();
    owned_model_ = std::move(model);
    model_ = owned_model_.get();
    session_ = nullptr;
    base_factor_epoch_ = model_->factorEpoch();
    epoch_base_ = had_source ? (previous + 1)
                             : std::max<std::uint64_t>(1, base_factor_epoch_);
}

gpr::GaussianProcessRegression& GprMeanPotential::model()
{
    if (model_ == nullptr) throw std::logic_error("GprMeanPotential: no model");
    return *model_;
}

const gpr::GaussianProcessRegression& GprMeanPotential::model() const
{
    if (model_ == nullptr) throw std::logic_error("GprMeanPotential: no model");
    return *model_;
}

std::uint64_t GprMeanPotential::surfaceEpoch() const noexcept
{
    if (session_ != nullptr) return session_->surfaceEpoch();
    if (model_ != nullptr) {
        const std::uint64_t factor = model_->factorEpoch();
        const std::uint64_t delta = factor - base_factor_epoch_;
        return epoch_base_ + delta;
    }
    return 0;
}

std::uint64_t GprMeanPotential::paramsKey() const noexcept
{
    return surfaceEpoch();
}

rgpot::PotCaps GprMeanPotential::caps() const noexcept
{
    return {.reentrancy = rgpot::Reentrancy::ProcessSerial, .periodic = true};
}

void GprMeanPotential::forceImpl(const rgpot::ForceInput& in,
                                 rgpot::ForceOut* out) const
{
    if (in.nAtoms == 0 || in.pos == nullptr || out == nullptr ||
        out->F == nullptr)
        throw std::invalid_argument(
            "GprMeanPotential::forceImpl: null input or output");
    const_cast<GprMeanPotential*>(this)->force(
        static_cast<long>(in.nAtoms), in.pos, in.atmnrs, out->F, &out->energy,
        &out->variance, in.box);
}

void GprMeanPotential::hessianVectorImpl(const rgpot::ForceInput& in,
                                         const double* direction,
                                         double* action) const
{
    if (in.nAtoms == 0 || in.pos == nullptr || direction == nullptr ||
        action == nullptr)
        throw std::invalid_argument(
            "GprMeanPotential::hessianVectorImpl: null input");
    validateSystem(static_cast<long>(in.nAtoms), in.atmnrs, in.box,
                   "hessianVectorImpl");
    const auto n = static_cast<Eigen::Index>(3 * in.nAtoms);
    gpr::Coord positions(1, n);
    for (Eigen::Index i = 0; i < n; ++i)
        positions(0, i) = in.pos[i];
    const Eigen::Map<const Eigen::VectorXd> vector(direction, n);
    // The prepared operator owns an exact refusal. The dispatched product
    // would replace that refusal with a finite-difference stencil. Energy
    // and gradient acquire the global model first; the action does the
    // same, so a parked or stale factor is not the answer.
    std::optional<gpr::neb::ActiveLearningSession::ModelLease> lease;
    auto& posterior = [this, &lease]() -> gpr::GaussianProcessRegression& {
        if (session_ == nullptr)
            return const_cast<GprMeanPotential*>(this)->model();
        lease.emplace(session_->acquireGlobalModel());
        return lease->gp();
    }();
    const auto apply = posterior.prepareMeanHessian(positions);
    Eigen::VectorXd result;
    if (!apply || !apply(vector, result) || result.size() != n)
        throw std::runtime_error("GP Hessian action is unavailable");
    std::copy_n(result.data(), n, action);
}

void GprMeanPotential::validateSystem(long N, const int* atomicNrs,
                                      const double* box,
                                      const char* caller) const
{
    const auto& config = model().getAtomsConfig();
    const std::string prefix =
        "GprMeanPotential::" + std::string(caller) + ": ";
    if (atomicNrs == nullptr || box == nullptr)
        throw std::invalid_argument(prefix +
                                    "atomic numbers or cell do not match GP");
    // A loaded configuration stores one atomic number and one mobility flag
    // per atom, frozen ones included. The query and the eOn callback pass
    // only the moving atoms, so the expected species are the moving entries.
    const auto species_n = config.atomicNrs.size();
    const bool full_system =
        species_n > 0 && config.is_frozen.size() == species_n;
    if (!full_system) {
        if (species_n != N)
            throw std::invalid_argument(
                prefix + "atomic numbers or cell do not match GP");
        for (long atom = 0; atom < N; ++atom) {
            if (atomicNrs[atom] != config.atomicNrs(0, atom))
                throw std::invalid_argument(prefix +
                                            "atomic numbers do not match GP");
        }
    } else {
        long moving = 0;
        for (Eigen::Index atom = 0; atom < species_n; ++atom) {
            if (config.is_frozen(0, atom) != MOVING_ATOM) continue;
            if (moving >= N || atomicNrs[moving] != config.atomicNrs(0, atom))
                throw std::invalid_argument(prefix +
                                            "atomic numbers do not match GP");
            ++moving;
        }
        if (moving != N)
            throw std::invalid_argument(
                prefix + "atomic numbers or cell do not match GP");
    }
    constexpr double kCellRtol = 1.0e-12;
    // Periodicity is the stored cell: initialize() zeros open axes, and a
    // nonzero row is a periodic lattice vector. Scale the tolerance by those
    // rows only. A longer vacuum vector must not widen it, and a cell with
    // no periodic row has nothing to compare.
    const auto periodic = gpr::geometry::cellPeriodicAxes(config.cell);
    double cell_scale = 1.0;
    bool any_periodic = false;
    for (int row = 0; row < 3; ++row) {
        if (!periodic[static_cast<std::size_t>(row)]) continue;
        any_periodic = true;
        for (int col = 0; col < 3; ++col) {
            const int entry = 3 * row + col;
            cell_scale = std::max(cell_scale, std::abs(config.cell[entry]));
        }
    }
    if (!any_periodic) return;
    const double cell_atol = kCellRtol * cell_scale;
    for (int row = 0; row < 3; ++row) {
        if (!periodic[static_cast<std::size_t>(row)]) continue;
        for (int col = 0; col < 3; ++col) {
            const int entry = 3 * row + col;
            if (!(std::abs(box[entry] - config.cell[entry]) <= cell_atol))
                throw std::invalid_argument(prefix + "cell does not match GP");
        }
    }
}

void GprMeanPotential::force(long N, const double* R, const int* atomicNrs,
                             double* F, double* U, double* variance,
                             const double* box)
{
    if (N <= 0 || R == nullptr || F == nullptr || U == nullptr)
        throw std::invalid_argument("GprMeanPotential::force: null input");
    validateSystem(N, atomicNrs, box, "force");
    gpr::Observation query;
    query.R.resize(1, 3 * N);
    for (long i = 0; i < 3 * N; ++i)
        query.R(0, i) = R[i];
    if (session_ != nullptr)
        session_->predictAtImage(-1, query);
    else
        model().calculatePotentialDispatched(query);
    *U = (query.E.size() > 0) ? query.E(0, 0) : 0.0;
    if (query.G.rows() > 0 && query.G.cols() == 3 * N) {
        for (long i = 0; i < 3 * N; ++i)
            F[i] = -query.G(0, i);
    } else {
        for (long i = 0; i < 3 * N; ++i)
            F[i] = 0.0;
    }
    if (variance != nullptr) {
        Eigen::RowVectorXd gate;
        if (model().tryGateEnergyVariance(query, gate) && gate.size() > 0)
            *variance = gate(0);
        else {
            model().calculateVarianceDispatched(query);
            *variance = (query.E.size() > 0) ? query.E(0, 0) : 0.0;
        }
    }
}

void GprMeanPotential::forceBatch(long N, std::size_t B, const double* R,
                                  const int* atomicNrs, double* F, double* U,
                                  const double* box)
{
    if (N <= 0 || B == 0 || R == nullptr || F == nullptr || U == nullptr)
        throw std::invalid_argument("GprMeanPotential::forceBatch: null input");
    validateSystem(N, atomicNrs, box, "forceBatch");
    std::vector<gpr::Observation> queries(B);
    std::vector<gpr::Observation*> ptrs(B, nullptr);
    for (std::size_t b = 0; b < B; ++b) {
        queries[b].R.resize(1, 3 * N);
        for (long i = 0; i < 3 * N; ++i)
            queries[b].R(0, i) = R[b * static_cast<std::size_t>(3 * N) +
                                   static_cast<std::size_t>(i)];
        ptrs[b] = &queries[b];
    }
    // hessianVectorImpl leases the global model because a parked image
    // factor is not this posterior. The batch predict has to do the same
    // before calculatePotentialBatch reads the cached factor.
    std::optional<gpr::neb::ActiveLearningSession::ModelLease> lease;
    auto& posterior = [this, &lease]() -> gpr::GaussianProcessRegression& {
        if (session_ == nullptr) return model();
        lease.emplace(session_->acquireGlobalModel());
        return lease->gp();
    }();
    posterior.calculatePotentialBatch(ptrs);
    for (std::size_t b = 0; b < B; ++b) {
        U[b] = (queries[b].E.size() > 0) ? queries[b].E(0, 0) : 0.0;
        if (queries[b].G.rows() > 0 && queries[b].G.cols() == 3 * N) {
            for (long i = 0; i < 3 * N; ++i)
                F[b * static_cast<std::size_t>(3 * N) +
                  static_cast<std::size_t>(i)] = -queries[b].G(0, i);
        } else {
            for (long i = 0; i < 3 * N; ++i)
                F[b * static_cast<std::size_t>(3 * N) +
                  static_cast<std::size_t>(i)] = 0.0;
        }
    }
}

PotentialWrapper GprMeanPotential::asWrapper()
{
    GprMeanPotential* self = this;
    auto wrapper = PotentialWrapper(
        [self](long N, const double* R, const int* atomicNrs, double* F,
               double* U, double* energy_noise_rms, const double* box) {
            // force() stores energy and forces as it goes. Hold them until
            // the variance converts, so a throw leaves the caller buffers
            // untouched. N <= 0 or a null output still hits force()'s own
            // rejection, which writes nothing.
            const bool scratch = N > 0 && F != nullptr && U != nullptr;
            const std::size_t n_coord =
                scratch ? static_cast<std::size_t>(N) * 3 : 0;
            std::vector<double> scratch_forces(n_coord);
            double scratch_energy = 0.0;
            double variance = 0.0;
            self->force(N, R, atomicNrs, scratch ? scratch_forces.data() : F,
                        scratch ? &scratch_energy : U,
                        energy_noise_rms != nullptr ? &variance : nullptr, box);
            const double energy_rms = energy_noise_rms != nullptr
                                          ? energyVarianceToRms(variance)
                                          : 0.0;
            if (scratch) {
                std::copy_n(scratch_forces.data(), n_coord, F);
                *U = scratch_energy;
            }
            if (energy_noise_rms != nullptr) *energy_noise_rms = energy_rms;
        });
    wrapper.setForceBatch([self](long N, std::size_t B, const double* R,
                                 const int* atomicNrs, double* F, double* U,
                                 const double* box) {
        // The batch predicts means only; the single call carries the
        // gate variance.
        self->forceBatch(N, B, R, atomicNrs, F, U, box);
    });
    return wrapper;
}

}  // namespace pot
