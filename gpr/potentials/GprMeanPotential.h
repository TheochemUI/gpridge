// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_POTENTIALS_GPRMEANPOTENTIAL_H_
#define GPR_POTENTIALS_GPRMEANPOTENTIAL_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "PotentialWrapper.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "rgpot/Potential.hpp"

namespace gpr {
namespace neb {
class ActiveLearningSession;
}
}  // namespace gpr

namespace pot {

/// Frozen-or-live GP surface as a PotentialWrapper.
///
/// Mean energy and gradient come from the cached factorization. Energy
/// variance uses tryGateEnergyVariance (cheap Pmat) and falls back to
/// calculateVariance. surfaceEpoch() is epoch_base_ plus the factor delta
/// (factorEpoch() - base_factor_epoch_), or the session surface epoch when
/// this surface follows one, so a host cache key cannot reuse a stale PES.
class GprMeanPotential : public rgpot::Potential<GprMeanPotential> {
public:
    using rgpot::Potential<GprMeanPotential>::forceBatch;

    explicit GprMeanPotential(gpr::GaussianProcessRegression& model);
    explicit GprMeanPotential(
        std::shared_ptr<gpr::GaussianProcessRegression> model);
    explicit GprMeanPotential(gpr::neb::ActiveLearningSession& session);
    void resetModel(std::shared_ptr<gpr::GaussianProcessRegression> model);

    [[nodiscard]] std::uint64_t surfaceEpoch() const noexcept;
    [[nodiscard]] std::uint64_t paramsKey() const noexcept override;
    [[nodiscard]] rgpot::PotCaps caps() const noexcept override;
    void forceImpl(const rgpot::ForceInput& in,
                   rgpot::ForceOut* out) const override;
    void hessianVectorImpl(const rgpot::ForceInput& in, const double* direction,
                           double* action) const;

    void force(long N, const double* R, const int* atomicNrs, double* F,
               double* U, double* variance, const double* box);

    void forceBatch(long N, std::size_t B, const double* R,
                    const int* atomicNrs, double* F, double* U,
                    const double* box);

    [[nodiscard]] PotentialWrapper asWrapper();

private:
    std::shared_ptr<gpr::GaussianProcessRegression> owned_model_;
    std::uint64_t epoch_base_ = 0;
    std::uint64_t base_factor_epoch_ = 0;
    gpr::GaussianProcessRegression* model_ = nullptr;
    gpr::neb::ActiveLearningSession* session_ = nullptr;

    [[nodiscard]] gpr::GaussianProcessRegression& model();
    [[nodiscard]] const gpr::GaussianProcessRegression& model() const;
    void validateSystem(long N, const int* atomicNrs, const double* box,
                        const char* caller) const;
};

}  // namespace pot

#endif
