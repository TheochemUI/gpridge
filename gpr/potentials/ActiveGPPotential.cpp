// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ActiveGPPotential.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace pot {

namespace {

/// Adapt an rgpot oracle to the raw-pointer callback ActiveGP takes.
/// The surrogate owns no rgpot types, so the conversion lives here
/// rather than widening ActiveGP's contract.
ActiveGP::OracleFn wrapOracle(std::shared_ptr<rgpot::PotentialBase> oracle)
{
    return [oracle](long n_atoms, const double* positions,
                    const int* atomic_nrs, const double* box, double* energy,
                    double* forces) -> int {
        if (!oracle) return -1;
        // A negative count casts to a huge size_t. A null species
        // pointer or a null cell is not a readable geometry.
        if (n_atoms <= 0 || n_atoms > std::numeric_limits<long>::max() / 3 ||
            positions == nullptr || atomic_nrs == nullptr || box == nullptr)
            return -1;
        const auto n = static_cast<std::size_t>(n_atoms);

        rgpot::types::AtomMatrix pos(n, 3);
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t d = 0; d < 3; ++d)
                pos(a, d) = positions[a * 3 + d];

        const std::vector<int> types(atomic_nrs, atomic_nrs + n_atoms);

        std::array<std::array<double, 3>, 3> cell{};
        for (std::size_t r = 0; r < 3; ++r)
            for (std::size_t c = 0; c < 3; ++c)
                cell[r][c] = box[r * 3 + c];

        // An oracle that throws is a recoverable failure to the caller,
        // not a crash: ActiveGP propagates a nonzero return unchanged and
        // the host decides. A non-finite sample or a force matrix whose
        // shape is not n x 3 is the same kind of failure, and it is not
        // written into the caller buffers.
        try {
            const auto [e, f, unc] = (*oracle)(pos, types, cell);
            (void)unc;
            if (!std::isfinite(e) || f.rows() != static_cast<Eigen::Index>(n) ||
                f.cols() != 3)
                return 1;
            for (std::size_t a = 0; a < n; ++a)
                for (std::size_t d = 0; d < 3; ++d)
                    if (!std::isfinite(f(a, d))) return 1;
            if (energy != nullptr) *energy = e;
            if (forces != nullptr) {
                for (std::size_t a = 0; a < n; ++a)
                    for (std::size_t d = 0; d < 3; ++d)
                        forces[a * 3 + d] = f(a, d);
            }
        } catch (const std::exception&) {
            return 1;
        }
        return 0;
    };
}

}  // namespace

ActiveGPPotential::ActiveGPPotential(
    std::shared_ptr<gpr::neb::ActiveLearningSession> session,
    std::shared_ptr<rgpot::PotentialBase> oracle, Config config)
    : rgpot::PotentialBase(rgpot::PotType::UNKNOWN),
      oracle_(std::move(oracle)),
      surrogate_(std::move(session), wrapOracle(oracle_), config)
{
    if (!oracle_) {
        throw std::invalid_argument(
            "ActiveGPPotential needs an oracle to learn from");
    }
}

std::tuple<double, rgpot::types::AtomMatrix, double>
ActiveGPPotential::operator()(const rgpot::types::AtomMatrix& positions,
                              const std::vector<int>& atmtypes,
                              const std::array<std::array<double, 3>, 3>& box)
{
    const std::size_t n = positions.rows();
    if (atmtypes.size() != n) {
        throw std::invalid_argument(
            "ActiveGPPotential: one atomic number per row of positions");
    }

    std::vector<double> flat_pos(n * 3);
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t d = 0; d < 3; ++d)
            flat_pos[a * 3 + d] = positions(a, d);

    std::array<double, 9> flat_box{};
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            flat_box[r * 3 + c] = box[r][c];

    std::vector<double> flat_forces(n * 3, 0.0);
    double energy = 0.0;
    double variance = 0.0;

    const int rc = surrogate_.force(static_cast<long>(n), flat_pos.data(),
                                    atmtypes.data(), flat_forces.data(),
                                    &energy, &variance, flat_box.data());
    if (rc != 0) {
        throw std::runtime_error(
            "ActiveGPPotential: oracle failed and the posterior was not "
            "resolved enough to answer without it");
    }

    rgpot::types::AtomMatrix forces(n, 3);
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t d = 0; d < 3; ++d)
            forces(a, d) = flat_forces[a * 3 + d];

    // force() gates on the energy variance and reports zero when the
    // oracle answered; the scale operator() publishes is a standard
    // deviation, so take the root and let the zero through as it is.
    const double sigma = variance > 0.0 ? std::sqrt(variance) : 0.0;
    return {energy, forces, sigma};
}

}  // namespace pot
