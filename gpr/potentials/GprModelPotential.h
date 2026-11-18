// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"
#include "rgpot/Potential.hpp"

namespace pot {

/// A frozen C-API GP/TP model presented as an ordinary rgpot potential.
///
/// The rgpot uncertainty slot carries predictive energy variance. The
/// componentwise predictive force variances from the same call are available
/// through predict(), since PotentialBase has no force-variance output.
class GprModelPotential final : public rgpot::PotentialBase {
public:
    struct Prediction {
        double energy = 0.0;
        rgpot::types::AtomMatrix forces;
        double energy_variance = 0.0;
        rgpot::types::AtomMatrix force_variances;
    };

    /// Non-owning view of an already-trained C API model.
    explicit GprModelPotential(gpr_model_t model);
    /// Load and own a model saved by gpr_model_save().
    explicit GprModelPotential(const std::string& path);

    [[nodiscard]] Prediction predict(
        const rgpot::types::AtomMatrix& positions) const;

    /// Opaque C model used by active wrappers for checked online updates.
    [[nodiscard]] gpr_model_t handle() const noexcept
    {
        return model_.get();
    }

    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions,
        const std::vector<int>& atomic_numbers,
        const std::array<std::array<double, 3>, 3>& box) override;

private:
    struct ModelDeleter {
        bool owned = false;
        void operator()(gpr_model_s* model) const noexcept;
    };
    std::shared_ptr<gpr_model_s> model_;
};

std::unique_ptr<rgpot::PotentialBase> loadGprModelPotential(
    const std::string& path);

}  // namespace pot
