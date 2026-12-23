// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_POTENTIALS_ACTIVEGPPOTENTIAL_H_
#define GPR_POTENTIALS_ACTIVEGPPOTENTIAL_H_

#include <memory>

#include "ActiveGP.h"
#include "rgpot/Potential.hpp"

namespace pot {

/// The learning surrogate as an rgpot potential wrapping an rgpot
/// potential.
///
/// ActiveGP already carries the learn-on-the-fly semantics, but it
/// takes its oracle as a raw callback and answers on a raw-pointer
/// signature, so only a caller written against gpridge can hold it.
/// This states the same object in rgpot's own contract: it consumes a
/// PotentialBase as the oracle and IS a PotentialBase to whoever holds
/// it, which is what lets a host compose it -- eOn selecting a backend,
/// ASE through the rgpot bindings -- without knowing a Gaussian process
/// is involved.
///
/// The third element of the returned tuple is the posterior energy
/// standard deviation in eV, the uncertainty scale operator() already
/// documents. ActiveGP writes zero to that channel whenever the oracle
/// answered, so a zero there marks a ground-truth call rather than a
/// confident prediction: a host reading it as confidence has the meaning
/// backwards. The channel has no room for the deviations of the forces,
/// which the gate compares with the noise as well.
///
/// PotType has no arm for a surrogate, and minting one is a change to
/// the shared potentials schema rather than to this file, so the type
/// reports UNKNOWN until that lands. Hosts dispatch on the object, not
/// on the tag.
class ActiveGPPotential final : public rgpot::PotentialBase {
public:
    using Config = ActiveGPConfig;

    /// @param session  the model this surrogate learns into.
    /// @param oracle   ground truth; held for the surrogate's lifetime.
    /// @param config   gate, force certification, and refit cadence.
    ActiveGPPotential(std::shared_ptr<gpr::neb::ActiveLearningSession> session,
                      std::shared_ptr<rgpot::PotentialBase> oracle,
                      Config config = Config());

    /// Energy, forces, and posterior energy standard deviation (eV);
    /// zero marks an answer that came from the oracle.
    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions,
        const std::vector<int>& atmtypes,
        const std::array<std::array<double, 3>, 3>& box) override;

    /// Surface epoch; changes only when an incorporation moved the
    /// posterior, so a host may key a cache on it.
    [[nodiscard]] std::uint64_t modelState() const noexcept
    {
        return surrogate_.modelState();
    }

    [[nodiscard]] long oracleCalls() const noexcept
    {
        return surrogate_.oracleCalls();
    }

    [[nodiscard]] long trainingSize() const noexcept
    {
        return surrogate_.trainingSize();
    }

    /// Host-declared incorporation boundary.
    void incorporate()
    {
        surrogate_.incorporate();
    }

    /// The acquisition channel, kept on the concrete type: PotentialBase
    /// declares no batch entry point, so a host reaching for band-wide
    /// argmax-variance selection holds this type rather than the base.
    ActiveGP& surrogate() noexcept
    {
        return surrogate_;
    }

private:
    std::shared_ptr<rgpot::PotentialBase> oracle_;
    ActiveGP surrogate_;
};

}  // namespace pot

#endif
