// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// libFuzzer driver for the public C API.
//
// Each input is a stream of opcodes. A null handle, a handle that was
// already destroyed, a coordinate count that does not fit in int, a
// short checked buffer, and a non-finite hyperparameter must come back
// as a status code. The process must keep running.
//
// Opcodes (one byte, then the operands named below):
//   1 u8          create N=1+(u8%3) moving atoms
//   2 u8          adversarial atoms create (see the switch)
//   3 u8          destroy the atoms handle; the low bit destroys it again
//   4 u8          create a GP (even) or TP (odd) model
//   5 u8          destroy the model; the low bit destroys it again
//   6 u8          init; u8==0 keeps finite defaults, otherwise one field is NaN
//   7 u8          train_checked; the low bit lies about the buffer length
//   8             predict_checked on the dangling or live model
//   9             predict_variance_checked
//   10            predict_batch_checked, two queries, no variance
//   11 u8         set_sigma2: 0 NaN, 1 negative, otherwise a positive value
//   12            Lennard-Jones with a coordinate count that does not fit
//   13 u8         potential_from_force; the low bit destroys the handle twice
//   14            predict after an explicit model destroy (use after free)
//   15            atoms_n_moving, including on a destroyed handle
//   16 u8         GP-NEB entry with adversarial n_coords values

#include <cstdint>
#include <limits>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"

namespace {

class Input {
public:
    Input(const uint8_t* data, std::size_t size) : data_(data), size_(size) { }

    [[nodiscard]] uint8_t u8()
    {
        if (index_ >= size_) return 0;
        return data_[index_++];
    }

    [[nodiscard]] bool empty() const
    {
        return index_ >= size_;
    }

private:
    const uint8_t* data_;
    std::size_t size_;
    std::size_t index_ = 0;
};

}  // namespace

extern "C" void gpr_fuzz_silent_force(long, const double*, const int*,
                                      double* forces, double* energy, double*,
                                      const double*, void*)
{
    if (energy) *energy = 0.0;
    if (forces) forces[0] = 0.0;
}

extern "C" void gpr_fuzz_silent_oracle(int n_coords, const double* positions,
                                       double* energy, double* gradient, void*)
{
    if (!positions || !energy || !gradient) return;
    *energy = 0.0;
    for (int i = 0; i < n_coords; ++i)
        gradient[i] = 0.0;
}

namespace {

struct Session {
    gpr_atoms_t atoms = nullptr;
    bool atoms_live = false;
    gpr_model_t model = nullptr;
    bool model_live = false;
    int n_coords = 0;

    void drop_atoms()
    {
        if (!atoms_live) return;
        gpr_atoms_destroy(atoms);
        atoms_live = false;
    }

    void drop_model()
    {
        if (!model_live) return;
        gpr_model_destroy(model);
        model_live = false;
    }

    ~Session()
    {
        drop_model();
        drop_atoms();
    }
};

void create_simple(Session& session, int n_atoms)
{
    session.drop_atoms();
    session.atoms = gpr_atoms_create_simple(n_atoms);
    session.atoms_live = session.atoms != nullptr;
    session.n_coords =
        session.atoms_live ? 3 * gpr_atoms_n_moving(session.atoms) : 0;
}

void adversarial_atoms(Session& session, uint8_t kind)
{
    gpr_atoms_config_t config = gpr_atoms_config_defaults();
    // One coordinate is enough for the count that does not fit: that call
    // must return before it reads. A count of 1 has to come with three
    // coordinates, because the descriptor has no separate length.
    double overflow_slot = 0.0;
    double finite[3] = {};
    const int types[2] = {0, 99};
    config.positions = &overflow_slot;
    switch (kind % 5) {
        case 0:
            config.n_atoms_total = 0;
            break;
        case 1:
            // 3*N does not fit in the int coordinate index.
            config.n_atoms_total = std::numeric_limits<int>::max() / 3 + 1;
            break;
        case 2:
            config.n_atoms_total = -1;
            break;
        case 3:
            config.n_atoms_total = 1;
            finite[0] = std::numeric_limits<double>::quiet_NaN();
            config.positions = finite;
            break;
        default:
            config.n_atoms_total = 2;
            config.atom_types = types;
            config.positions = nullptr;
            break;
    }
    session.drop_atoms();
    session.atoms = gpr_atoms_create(&config);
    session.atoms_live = session.atoms != nullptr;
    session.n_coords =
        session.atoms_live ? 3 * gpr_atoms_n_moving(session.atoms) : 0;
}

void init_model(Session& session, uint8_t tag)
{
    if (!session.model_live || !session.atoms_live) {
        (void)gpr_model_init(session.model, nullptr, session.atoms);
        return;
    }
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 2;
    config.report_level = 0;
    if (tag != 0) {
        const double poison = std::numeric_limits<double>::quiet_NaN();
        switch (tag % 4) {
            case 1:
                config.sigma2 = poison;
                break;
            case 2:
                config.jitter_sigma2 = std::numeric_limits<double>::infinity();
                break;
            default:
                config.prior_s2 = poison;
                break;
        }
    }
    (void)gpr_model_init(session.model, &config, session.atoms);
    session.n_coords = 3 * gpr_atoms_n_moving(session.atoms);
}

void train_checked(Session& session, uint8_t tag)
{
    constexpr int kObs = 2;
    constexpr int kCoords = 6;
    double positions[kObs * kCoords] = {};
    double energies[kObs] = {0.1, 0.2};
    double gradients[kObs * kCoords] = {};
    positions[3] = 1.0;
    gradients[0] = 0.1;
    const int n_obs = session.n_coords == kCoords ? kObs : 1;
    const int n_coords = session.n_coords > 0 ? session.n_coords : kCoords;
    std::size_t r_len = static_cast<std::size_t>(n_obs) * n_coords;
    std::size_t e_len = static_cast<std::size_t>(n_obs);
    std::size_t g_len = r_len;
    if (tag & 1U) {
        r_len = 1;
        e_len = 0;
        g_len = 1;
    }
    // The buffers above are kObs*kCoords. A live model whose moving-atom
    // count is not 2 must not be asked to read past them, so the honest
    // path only runs for that shape. Every other shape goes through the
    // short-buffer path, which the checked entry point has to reject.
    if (session.n_coords != kCoords) {
        r_len = 1;
        g_len = 1;
    }
    (void)gpr_model_train_checked(session.model, positions, r_len, energies,
                                  e_len, gradients, g_len, n_obs, n_coords);
}

void fill_query(double* query, int n_coords)
{
    for (int i = 0; i < n_coords && i < 6; ++i)
        query[i] = 0.25 * (i + 1);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
    Input input(data, size);
    Session session;
    // Bound the work one input can ask for. libFuzzer's own timeout is
    // the backstop; this keeps a long random stream on the small API.
    for (int step = 0; step < 24 && !input.empty(); ++step) {
        switch (input.u8()) {
            case 1:
                create_simple(session, 1 + static_cast<int>(input.u8() % 3));
                break;
            case 2:
                adversarial_atoms(session, input.u8());
                break;
            case 3:
                gpr_atoms_destroy(session.atoms);
                session.atoms_live = false;
                if (input.u8() & 1U) gpr_atoms_destroy(session.atoms);
                break;
            case 4: {
                session.drop_model();
                const auto type =
                    (input.u8() & 1U) ? GPR_MODEL_TP : GPR_MODEL_GP;
                session.model = gpr_model_create(type);
                session.model_live = session.model != nullptr;
                break;
            }
            case 5:
                gpr_model_destroy(session.model);
                session.model_live = false;
                if (input.u8() & 1U) gpr_model_destroy(session.model);
                break;
            case 6:
                init_model(session, input.u8());
                break;
            case 7:
                train_checked(session, input.u8());
                break;
            case 8: {
                double query[6] = {};
                double energy = 0.0;
                double gradient[6] = {};
                const int n_coords =
                    session.n_coords > 0 ? session.n_coords : 6;
                // The arrays hold six doubles. A wider model is asked with a
                // short length so the checked entry rejects the call.
                const std::size_t claimed =
                    n_coords <= 6 ? static_cast<std::size_t>(n_coords) : 1;
                fill_query(query, n_coords <= 6 ? n_coords : 6);
                (void)gpr_model_predict_checked(session.model, query, claimed,
                                                &energy, gradient, claimed,
                                                n_coords);
                break;
            }
            case 9: {
                double query[6] = {};
                double variance = 0.0;
                double gradient[6] = {};
                const int n_coords =
                    session.n_coords > 0 ? session.n_coords : 6;
                const std::size_t claimed =
                    n_coords <= 6 ? static_cast<std::size_t>(n_coords) : 1;
                (void)gpr_model_predict_variance_checked(
                    session.model, query, claimed, &variance, gradient, claimed,
                    n_coords);
                break;
            }
            case 10: {
                double queries[12] = {};
                double energies[2] = {};
                double gradients[12] = {};
                const int n_coords =
                    session.n_coords > 0 ? session.n_coords : 6;
                const std::size_t row =
                    n_coords <= 6 ? static_cast<std::size_t>(n_coords) : 1;
                (void)gpr_model_predict_batch_checked(
                    session.model, queries, 2 * row, energies, 2, gradients,
                    2 * row, nullptr, 0, nullptr, 0, 2, n_coords);
                break;
            }
            case 11: {
                const uint8_t tag = input.u8();
                double value = 1e-6;
                if (tag == 0) value = std::numeric_limits<double>::quiet_NaN();
                if (tag == 1) value = -1.0;
                (void)gpr_model_set_sigma2(session.model, value);
                break;
            }
            case 12: {
                double coordinate = 0.0;
                double energy = 0.0;
                double gradient = 0.0;
                (void)gpr_potential_lj(&coordinate,
                                       std::numeric_limits<int>::max() / 3 + 1,
                                       1.0, 1.0, &energy, &gradient);
                break;
            }
            case 13: {
                gpr_potential_t potential =
                    gpr_potential_from_force(gpr_fuzz_silent_force, nullptr);
                gpr_potential_destroy(potential);
                if (input.u8() & 1U) gpr_potential_destroy(potential);
                break;
            }
            case 14:
                if (session.model_live) {
                    gpr_model_destroy(session.model);
                    session.model_live = false;
                }
                {
                    double query[6] = {};
                    double energy = 0.0;
                    double gradient[6] = {};
                    (void)gpr_model_predict(session.model, query, &energy,
                                            gradient, 6);
                }
                break;
            case 15:
                (void)gpr_atoms_n_moving(session.atoms);
                (void)gpr_atoms_n_pairtypes(session.atoms);
                (void)gpr_model_type(session.model);
                (void)gpr_model_n_observations(session.model);
                (void)gpr_model_fit_iterations(session.model);
                (void)gpr_model_fit_stop_reason(session.model);
                (void)gpr_last_error();
                (void)gpr_last_status();
                break;
            case 16: {
                gpr_neb_config_t config = gpr_neb_config_defaults();
                config.mode = GPR_NEB_GP_OIE;
                const int baseline_coords =
                    session.n_coords > 0 ? session.n_coords : 6;
                int claimed_coords = baseline_coords;
                switch (input.u8() % 3) {
                    case 0:
                        claimed_coords = std::numeric_limits<int>::max();
                        break;
                    case 1:
                        claimed_coords = std::numeric_limits<int>::min();
                        break;
                    default:
                        break;
                }
                std::vector<double> r_initial(baseline_coords, 0.0);
                std::vector<double> r_final(baseline_coords, 0.0);
                if (baseline_coords >= 4) {
                    r_initial[3] = 1.2;
                    r_final[3] = 1.4;
                }
                gpr_neb_t result = gpr_neb_search_gp(
                    gpr_fuzz_silent_oracle, nullptr, session.atoms, nullptr,
                    r_initial.data(), r_final.data(), claimed_coords, 3,
                    &config);
                gpr_neb_result_destroy(result);
                break;
            }
            default:
                (void)gpr_status_name(static_cast<int>(input.u8()));
                break;
        }
    }
    return 0;
}
