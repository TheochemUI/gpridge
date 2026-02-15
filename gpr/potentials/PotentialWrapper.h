// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

//
//  PotentialWrapper.h
//  gpr_dimer
//
//  Type-erased wrapper for potential energy surfaces.
//

#ifndef PotentialWrapper_h
#define PotentialWrapper_h

#include <functional>
#include <stdexcept>
#include <utility>

#ifdef USE_CAPNP
struct PotClient;
#endif

#ifdef USE_RGPOT
#include "rgpot/types/AtomMatrix.hpp"
#endif

namespace pot {

/**
 * @brief Type-erased wrapper around any potential that provides a force()
 * interface.
 *
 * Accepts a std::function with the legacy EON force() signature, allowing
 * any potential (EAM, Morse, rgpot, RPC, lambda) to be used without
 * templates.
 */
class PotentialWrapper {
public:
    using ForceFn = std::function<void(
        long N, const double* R, const int* atomicNrs, double* F, double* U,
        double* variance, const double* box)>;

    explicit PotentialWrapper(ForceFn fn) : m_force(std::move(fn))
    {
        if (!m_force) {
            throw std::invalid_argument(
                "PotentialWrapper: force function must not be null");
        }
    }

    /**
     * @brief Invoke the wrapped potential.
     */
    void force(long N, const double* R, const int* atomicNrs, double* F,
               double* U, double* variance, const double* box)
    {
        m_force(N, R, atomicNrs, F, U, variance, box);
    }

#ifdef USE_RGPOT
    /**
     * @brief Factory: adapt an rgpot PotentialBase subclass.
     *
     * Bridges rgpot's operator()(AtomMatrix, vector<int>, box) -> (energy,
     * AtomMatrix) to the legacy force() signature.
     */
    template <typename RgPot>
    static PotentialWrapper from_rgpot(RgPot& pot)
    {
        return PotentialWrapper(
            [&pot](long N, const double* R, const int* atomicNrs, double* F,
                   double* U, double* /*variance*/, const double* box) {
                // Build AtomMatrix from flat array (row-major, N x 3)
                rgpot::types::AtomMatrix positions(static_cast<size_t>(N), 3);
                for (long i = 0; i < N; ++i) {
                    positions(static_cast<size_t>(i), 0) = R[3 * i];
                    positions(static_cast<size_t>(i), 1) = R[3 * i + 1];
                    positions(static_cast<size_t>(i), 2) = R[3 * i + 2];
                }

                // Build atmtypes vector
                std::vector<int> atmtypes(atomicNrs, atomicNrs + N);

                // Build box array
                std::array<std::array<double, 3>, 3> cell;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        cell[static_cast<size_t>(r)][static_cast<size_t>(c)] =
                            box[r * 3 + c];
                    }
                }

                // Call the rgpot potential
                auto [energy, forces] = pot(positions, atmtypes, cell);

                // Write back energy
                if (U) *U = energy;

                // Write back forces (row-major N x 3)
                if (F) {
                    for (long i = 0; i < N; ++i) {
                        F[3 * i] = forces(static_cast<size_t>(i), 0);
                        F[3 * i + 1] = forces(static_cast<size_t>(i), 1);
                        F[3 * i + 2] = forces(static_cast<size_t>(i), 2);
                    }
                }
            });
    }
#endif

#ifdef USE_CAPNP
    /**
     * @brief Factory: adapt an RPC client.
     */
    static PotentialWrapper from_rpc_client(PotClient* client);
#endif

private:
    ForceFn m_force;
};

} /* End namespace pot */

#endif /* PotentialWrapper_h */
