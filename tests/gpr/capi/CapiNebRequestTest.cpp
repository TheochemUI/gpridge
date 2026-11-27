// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The per-thread NEB request set by gpr_neb_request_sidpp and
// gpr_neb_request_index_certificate:
//  - every search entry point consumes the SIDPP request, and clears it when
//    the search is rejected, including searches that reach their entry
//    through a GP mode;
//  - a rejected search leaves the index-certificate request for the next
//    search, as it did before the SIDPP request existed;
//  - a periodic band takes its initializer from gpr_periodic_band_config_t
//    alone, so the SIDPP request has no effect there;
//  - the index-certificate request's step wins over the local band's
//    certificate_step on a periodic band;
//  - the request belongs to the thread that set it.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"
#include "gpr/neb/VibrationalIndexGate.h"

namespace {

constexpr int kAtoms = 3;
constexpr int kCoords = 3 * kAtoms;
constexpr int kInterior = 5;
constexpr int kTotal = kInterior + 2;

const double kReactant[kCoords] = {-0.5612310241546865,
                                   0.0,
                                   0.0,
                                   0.5612310241546865,
                                   0.0,
                                   0.0,
                                   -0.75,
                                   0.95,
                                   0.15};
const double kProduct[kCoords] = {-0.5612310241546865,
                                  0.0,
                                  0.0,
                                  0.5612310241546865,
                                  0.0,
                                  0.0,
                                  0.75,
                                  -0.95,
                                  0.35};
const int kAtomicNrs[kAtoms] = {18, 18, 18};
const double kBox[9] = {20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0};

struct Recorder {
    long calls = 0;
    std::vector<std::vector<double>> positions;
};

void lj_oracle(int n_coords, const double* x, double* energy, double* gradient,
               void* user_data)
{
    auto* recorder = static_cast<Recorder*>(user_data);
    ++recorder->calls;
    recorder->positions.emplace_back(x, x + n_coords);
    gpr_potential_lj(x, n_coords / 3, 1.0, 1.0, energy, gradient);
}

void lj_force(long n_atoms, const double* R, const int* /*atomic_nrs*/,
              double* F, double* energy, double* energy_noise_rms,
              const double* /*box*/, void* /*user_data*/)
{
    std::vector<double> gradient(static_cast<std::size_t>(3 * n_atoms));
    gpr_potential_lj(R, static_cast<int>(n_atoms), 1.0, 1.0, energy,
                     gradient.data());
    for (std::size_t i = 0; i < gradient.size(); ++i)
        F[i] = -gradient[i];
    if (energy_noise_rms) *energy_noise_rms = 0.0;
}

void bowl(int n_coords, const double* x, double* energy, double* gradient,
          void* user_data)
{
    auto* recorder = static_cast<Recorder*>(user_data);
    if (recorder) {
        ++recorder->calls;
        recorder->positions.emplace_back(x, x + n_coords);
    }
    double e = 0.0;
    for (int i = 0; i < n_coords; ++i) {
        e += 0.5 * x[i] * x[i];
        gradient[i] = x[i];
    }
    *energy = e;
}

void bowl_force(long n_atoms, const double* positions,
                const int* /*atomic_nrs*/, double* forces, double* energy,
                double* energy_noise_rms, const double* /*box*/,
                void* user_data)
{
    auto* recorder = static_cast<Recorder*>(user_data);
    const int n_coords = static_cast<int>(3 * n_atoms);
    ++recorder->calls;
    recorder->positions.emplace_back(positions, positions + n_coords);
    *energy = 0.0;
    for (int i = 0; i < n_coords; ++i) {
        *energy += 0.5 * positions[i] * positions[i];
        forces[i] = -positions[i];
    }
    if (energy_noise_rms) *energy_noise_rms = 0.0;
}

struct Band {
    bool ok = false;
    std::vector<double> positions;
    std::vector<double> energies;
};

Band collect(gpr_neb_t result)
{
    Band band;
    if (!result) return band;
    band.ok = true;
    band.energies.resize(kTotal);
    EXPECT_EQ(gpr_neb_result_n_images(result), kTotal);
    EXPECT_EQ(gpr_neb_result_all_energies(result, band.energies.data(), kTotal),
              GPR_SUCCESS);
    for (int i = 0; i < kTotal; ++i) {
        std::vector<double> image(kCoords);
        EXPECT_EQ(
            gpr_neb_result_image_positions(result, i, image.data(), kCoords),
            GPR_SUCCESS);
        band.positions.insert(band.positions.end(), image.begin(), image.end());
    }
    gpr_neb_result_destroy(result);
    return band;
}

bool same_band(const Band& a, const Band& b)
{
    return a.ok && b.ok && a.positions.size() == b.positions.size() &&
           std::memcmp(a.positions.data(), b.positions.data(),
                       a.positions.size() * sizeof(double)) == 0 &&
           std::memcmp(a.energies.data(), b.energies.data(),
                       a.energies.size() * sizeof(double)) == 0;
}

double interior_linf(const Band& a, const Band& b)
{
    double linf = 0.0;
    for (int i = 1; i <= kInterior; ++i)
        for (int k = 0; k < kCoords; ++k)
            linf = std::max(
                linf,
                std::fabs(
                    a.positions[static_cast<std::size_t>(i * kCoords + k)] -
                    b.positions[static_cast<std::size_t>(i * kCoords + k)]));
    return linf;
}

gpr_neb_config_t band_config(gpr_neb_mode_t mode)
{
    gpr_neb_config_t cfg = gpr_neb_config_defaults();
    cfg.mode = mode;
    cfg.max_outer_iter = 0;
    cfg.n_atoms = kAtoms;
    cfg.use_idpp = 1;
    cfg.verbose = 0;
    return cfg;
}

// -1 leaves the SIDPP request unset.
void request_sidpp(int request)
{
    if (request >= 0) {
        ASSERT_EQ(gpr_neb_request_sidpp(request), GPR_SUCCESS);
    }
}

struct Handles {
    gpr_atoms_t atoms = nullptr;
    gpr_potential_t pot = nullptr;
    Handles()
        : atoms(gpr_atoms_create_simple(kAtoms)),
          pot(gpr_potential_from_force(lj_force, nullptr))
    {
    }
    ~Handles()
    {
        gpr_atoms_destroy(atoms);
        gpr_potential_destroy(pot);
    }
};

enum class Entry {
    Standard,
    StandardPotential,
    Local,
    LocalPotential,
    Gp,
    GpPotential,
    Ocineb,
    NestedGp,
    NestedGpPotential,
};

const std::array<Entry, 9> kEntries = {Entry::Standard,
                                       Entry::StandardPotential,
                                       Entry::Local,
                                       Entry::LocalPotential,
                                       Entry::Gp,
                                       Entry::GpPotential,
                                       Entry::Ocineb,
                                       Entry::NestedGp,
                                       Entry::NestedGpPotential};

const char* name_of(Entry entry)
{
    switch (entry) {
        case Entry::Standard:
            return "gpr_neb_search";
        case Entry::StandardPotential:
            return "gpr_neb_search_potential";
        case Entry::Local:
            return "gpr_neb_search_local";
        case Entry::LocalPotential:
            return "gpr_neb_search_local_potential";
        case Entry::Gp:
            return "gpr_neb_search_gp";
        case Entry::GpPotential:
            return "gpr_neb_search_gp_potential";
        case Entry::Ocineb:
            return "gpr_ocineb_search";
        case Entry::NestedGp:
            return "gpr_neb_search (GP mode)";
        case Entry::NestedGpPotential:
            return "gpr_neb_search_potential (GP mode)";
    }
    return "";
}

// One accepted search of the band, initial path only (max_outer_iter 0).
gpr_neb_t accepted_search(Entry entry, const Handles& h, Recorder& recorder)
{
    gpr_neb_config_t cfg = band_config(GPR_NEB_STANDARD);
    const gpr_local_band_config_t local = gpr_local_band_config_defaults();
    switch (entry) {
        case Entry::Standard:
            return gpr_neb_search(lj_oracle, &recorder, kReactant, kProduct,
                                  kCoords, kInterior, &cfg);
        case Entry::StandardPotential:
            return gpr_neb_search_potential(h.pot, kAtomicNrs, kBox, kReactant,
                                            kProduct, kCoords, kInterior, &cfg);
        case Entry::Local:
            cfg.mode = GPR_NEB_GP_LOCAL;
            return gpr_neb_search_local(lj_oracle, &recorder, h.atoms, nullptr,
                                        kReactant, kProduct, kCoords, kInterior,
                                        &cfg, &local);
        case Entry::LocalPotential:
            cfg.mode = GPR_NEB_GP_LOCAL;
            return gpr_neb_search_local_potential(
                h.pot, kAtomicNrs, nullptr, h.atoms, kReactant, kProduct,
                kCoords, kInterior, &cfg, &local);
        case Entry::Gp:
            cfg.mode = GPR_NEB_GP_OIE;
            return gpr_neb_search_gp(lj_oracle, &recorder, h.atoms, nullptr,
                                     kReactant, kProduct, kCoords, kInterior,
                                     &cfg);
        case Entry::GpPotential:
            cfg.mode = GPR_NEB_GP_OIE;
            return gpr_neb_search_gp_potential(h.pot, h.atoms, kBox, nullptr,
                                               kReactant, kProduct, kCoords,
                                               kInterior, &cfg);
        case Entry::Ocineb:
            cfg.mode = GPR_NEB_GP_OIE;
            return gpr_ocineb_search(lj_oracle, &recorder, h.atoms, nullptr,
                                     kReactant, kProduct, kCoords, kInterior,
                                     &cfg, nullptr);
        case Entry::NestedGp:
            cfg.mode = GPR_NEB_GP_OIE;
            return gpr_neb_search(lj_oracle, &recorder, kReactant, kProduct,
                                  kCoords, kInterior, &cfg);
        case Entry::NestedGpPotential:
            cfg.mode = GPR_NEB_GP_OIE;
            return gpr_neb_search_potential(h.pot, kAtomicNrs, kBox, kReactant,
                                            kProduct, kCoords, kInterior, &cfg);
    }
    return nullptr;
}

// A search that validation rejects. The reasons differ by entry point and
// some reject after the request has been read, which is the point.
gpr_neb_t rejected_search(Entry entry, const Handles& h, Recorder& recorder)
{
    gpr_neb_config_t cfg = band_config(GPR_NEB_STANDARD);
    const gpr_local_band_config_t local = gpr_local_band_config_defaults();
    switch (entry) {
        case Entry::Standard:
            return gpr_neb_search(nullptr, &recorder, kReactant, kProduct,
                                  kCoords, kInterior, &cfg);
        case Entry::StandardPotential:
            return gpr_neb_search_potential(h.pot, nullptr, kBox, kReactant,
                                            kProduct, kCoords, kInterior, &cfg);
        case Entry::Local:
            cfg.mode = GPR_NEB_GP_LOCAL;
            return gpr_neb_search_local(nullptr, &recorder, h.atoms, nullptr,
                                        kReactant, kProduct, kCoords, kInterior,
                                        &cfg, &local);
        case Entry::LocalPotential:
            cfg.mode = GPR_NEB_GP_LOCAL;
            return gpr_neb_search_local_potential(
                nullptr, kAtomicNrs, nullptr, h.atoms, kReactant, kProduct,
                kCoords, kInterior, &cfg, &local);
        case Entry::Gp:
            cfg.mode = GPR_NEB_STANDARD;
            return gpr_neb_search_gp(lj_oracle, &recorder, h.atoms, nullptr,
                                     kReactant, kProduct, kCoords, kInterior,
                                     &cfg);
        case Entry::GpPotential:
            cfg.mode = GPR_NEB_GP_OIE;
            return gpr_neb_search_gp_potential(nullptr, h.atoms, kBox, nullptr,
                                               kReactant, kProduct, kCoords,
                                               kInterior, &cfg);
        case Entry::Ocineb:
            cfg.mode = GPR_NEB_GP_OIE;
            return gpr_ocineb_search(nullptr, &recorder, h.atoms, nullptr,
                                     kReactant, kProduct, kCoords, kInterior,
                                     &cfg, nullptr);
        case Entry::NestedGp:
            // Rejected by the nested gpr_neb_search_gp, after the outer
            // entry has built the atoms and handed over.
            cfg.mode = GPR_NEB_GP_OIE;
            cfg.rff_features = -2;
            return gpr_neb_search(lj_oracle, &recorder, kReactant, kProduct,
                                  kCoords, kInterior, &cfg);
        case Entry::NestedGpPotential:
            cfg.mode = GPR_NEB_GP_OIE;
            cfg.rff_features = -2;
            return gpr_neb_search_potential(h.pot, kAtomicNrs, kBox, kReactant,
                                            kProduct, kCoords, kInterior, &cfg);
    }
    return nullptr;
}

// Entry points whose rejection happens before they read the config, or that
// are rejected by the entry's own mode check.
gpr_neb_t mode_rejected_search(bool potential, const Handles& h,
                               Recorder& recorder)
{
    gpr_neb_config_t cfg = band_config(GPR_NEB_GP_LOCAL);
    if (potential)
        return gpr_neb_search_potential(h.pot, kAtomicNrs, kBox, kReactant,
                                        kProduct, kCoords, kInterior, &cfg);
    return gpr_neb_search(lj_oracle, &recorder, kReactant, kProduct, kCoords,
                          kInterior, &cfg);
}

Band reference_band(int request)
{
    Recorder recorder;
    Handles handles;
    request_sidpp(request);
    return collect(accepted_search(Entry::Standard, handles, recorder));
}

// A config whose search certifies when asked: the harmonic bowl converges
// at once and the climbing image then gets its stencil.
gpr_neb_config_t certifying_config()
{
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    config.verbose = 0;
    config.max_outer_iter = 8;
    config.conv_tol = 10.0;
    config.climbing_image = 1;
    return config;
}

const double kBowlReactant[3] = {0.4, 0.0, 0.0};
const double kBowlProduct[3] = {-0.1, 0.0, 0.0};

long certificate_calls_of_bowl_search()
{
    // The certificate caches its stencil by geometry for the whole process,
    // and a cached stencil costs no calls.
    gpr::neb::resetForceStopStencilCache();
    const gpr_neb_config_t config = certifying_config();
    gpr_neb_t path = gpr_neb_search(bowl, nullptr, kBowlReactant, kBowlProduct,
                                    3, 3, &config);
    EXPECT_NE(path, nullptr) << gpr_last_error_message();
    if (!path) return -1;
    gpr_neb_report_t report{};
    report.struct_size = sizeof(report);
    EXPECT_EQ(gpr_neb_result_report(path, &report), GPR_SUCCESS);
    gpr_neb_result_destroy(path);
    return report.n_certificate_calls;
}

// The next search on the calling thread meets neither request.
void expect_no_sidpp_request_pending(const Band& sidpp_reference)
{
    EXPECT_TRUE(same_band(reference_band(-1), sidpp_reference));
}

void expect_no_certificate_request_pending()
{
    EXPECT_EQ(certificate_calls_of_bowl_search(), 0);
}

// The next search certifies, and the one after it does not.
void expect_certificate_request_pending()
{
    EXPECT_GT(certificate_calls_of_bowl_search(), 0);
    EXPECT_EQ(certificate_calls_of_bowl_search(), 0);
}

long string_mode_potential_calls = 0;

void counting_lj_force(long n_atoms, const double* R, const int* atomic_nrs,
                       double* F, double* energy, double* energy_noise_rms,
                       const double* box, void* user_data)
{
    ++string_mode_potential_calls;
    lj_force(n_atoms, R, atomic_nrs, F, energy, energy_noise_rms, box,
             user_data);
}

}  // namespace

TEST(CapiNebRequest, ReferenceBandsDiffer)
{
    const Band sidpp = reference_band(1);
    const Band idpp = reference_band(0);
    ASSERT_TRUE(sidpp.ok);
    ASSERT_TRUE(idpp.ok);
    EXPECT_TRUE(same_band(reference_band(-1), sidpp));
    EXPECT_GT(interior_linf(sidpp, idpp), 0.1);
    ASSERT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
    EXPECT_GT(certificate_calls_of_bowl_search(), 0);
    EXPECT_EQ(certificate_calls_of_bowl_search(), 0);
}

TEST(CapiNebRequest, SidppRequestSelectsTheInitializerOfEveryEntry)
{
    const Band sidpp = reference_band(1);
    const Band idpp = reference_band(0);
    ASSERT_TRUE(sidpp.ok && idpp.ok);
    for (const Entry entry: kEntries) {
        SCOPED_TRACE(name_of(entry));
        Handles handles;
        ASSERT_NE(handles.atoms, nullptr);
        ASSERT_NE(handles.pot, nullptr);
        Recorder recorder;

        request_sidpp(0);
        const Band classic = collect(accepted_search(entry, handles, recorder));
        ASSERT_TRUE(classic.ok) << gpr_last_error_message();
        EXPECT_LT(interior_linf(classic, idpp), 1e-9);
        EXPECT_GT(interior_linf(classic, sidpp), 0.1);

        request_sidpp(1);
        const Band requested =
            collect(accepted_search(entry, handles, recorder));
        ASSERT_TRUE(requested.ok) << gpr_last_error_message();
        EXPECT_LT(interior_linf(requested, sidpp), 1e-9);

        const Band unrequested =
            collect(accepted_search(entry, handles, recorder));
        ASSERT_TRUE(unrequested.ok) << gpr_last_error_message();
        EXPECT_LT(interior_linf(unrequested, sidpp), 1e-9);
    }
}

TEST(CapiNebRequest, AcceptedSearchConsumesTheSidppRequest)
{
    const Band sidpp = reference_band(1);
    ASSERT_TRUE(sidpp.ok);
    for (const Entry entry: kEntries) {
        SCOPED_TRACE(name_of(entry));
        Handles handles;
        Recorder recorder;
        request_sidpp(0);
        EXPECT_TRUE(collect(accepted_search(entry, handles, recorder)).ok);
        expect_no_sidpp_request_pending(sidpp);
    }
}

TEST(CapiNebRequest, RejectedSearchClearsTheSidppRequest)
{
    const Band sidpp = reference_band(1);
    ASSERT_TRUE(sidpp.ok);
    for (const Entry entry: kEntries) {
        SCOPED_TRACE(name_of(entry));
        Handles handles;
        Recorder recorder;
        request_sidpp(0);
        EXPECT_EQ(rejected_search(entry, handles, recorder), nullptr);
        EXPECT_NE(gpr_last_status(), GPR_SUCCESS);
        expect_no_sidpp_request_pending(sidpp);
    }
    for (const bool potential: {false, true}) {
        SCOPED_TRACE(potential ? "GP_LOCAL on gpr_neb_search_potential"
                               : "GP_LOCAL on gpr_neb_search");
        Handles handles;
        Recorder recorder;
        request_sidpp(0);
        EXPECT_EQ(mode_rejected_search(potential, handles, recorder), nullptr);
        EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
        expect_no_sidpp_request_pending(sidpp);
    }
}

TEST(CapiNebRequest, RejectedSearchLeavesTheIndexCertificateRequest)
{
    for (const Entry entry: kEntries) {
        SCOPED_TRACE(name_of(entry));
        Handles handles;
        Recorder recorder;
        ASSERT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
        EXPECT_EQ(rejected_search(entry, handles, recorder), nullptr);
        EXPECT_NE(gpr_last_status(), GPR_SUCCESS);
        expect_certificate_request_pending();
    }
    for (const bool potential: {false, true}) {
        SCOPED_TRACE(potential ? "GP_LOCAL on gpr_neb_search_potential"
                               : "GP_LOCAL on gpr_neb_search");
        Handles handles;
        Recorder recorder;
        ASSERT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
        EXPECT_EQ(mode_rejected_search(potential, handles, recorder), nullptr);
        expect_certificate_request_pending();
    }
}

// Mode 6 is the GP string. The plain entries reject it before the search,
// with the same status as GPR_NEB_GP_LOCAL and without asking for gp_setup.
TEST(CapiNebRequest, StringModeRejectedOnPlainEntries)
{
    Handles handles;
    Recorder recorder;
    gpr_neb_config_t cfg = band_config(static_cast<gpr_neb_mode_t>(6));
    gpr_neb_t result = gpr_neb_search(lj_oracle, &recorder, kReactant, kProduct,
                                      kCoords, kInterior, &cfg);
    EXPECT_EQ(result, nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    const std::string search_message = gpr_last_error_message();
    EXPECT_EQ(search_message.find("gp_setup"), std::string::npos)
        << search_message;
    EXPECT_EQ(recorder.calls, 0);

    string_mode_potential_calls = 0;
    gpr_potential_t pot = gpr_potential_from_force(counting_lj_force, nullptr);
    ASSERT_NE(pot, nullptr);
    cfg = band_config(static_cast<gpr_neb_mode_t>(6));
    result = gpr_neb_search_potential(pot, kAtomicNrs, kBox, kReactant,
                                      kProduct, kCoords, kInterior, &cfg);
    // Destroying the potential clears a non-oracle status, so the refusal
    // is read before that cleanup.
    EXPECT_EQ(result, nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    const std::string potential_message = gpr_last_error_message();
    gpr_potential_destroy(pot);
    EXPECT_EQ(potential_message.find("gp_setup"), std::string::npos)
        << potential_message;
    EXPECT_EQ(string_mode_potential_calls, 0);
}

TEST(CapiNebRequest, AcceptedSearchConsumesTheIndexCertificateRequest)
{
    for (const Entry entry: kEntries) {
        SCOPED_TRACE(name_of(entry));
        Handles handles;
        Recorder recorder;
        ASSERT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
        EXPECT_TRUE(collect(accepted_search(entry, handles, recorder)).ok);
        expect_no_certificate_request_pending();
    }
}

TEST(CapiNebRequest, RejectedPeriodicSearchesClearOnlyTheSidppRequest)
{
    const Band sidpp = reference_band(1);
    ASSERT_TRUE(sidpp.ok);
    Handles handles;
    Recorder recorder;
    gpr_periodic_band_config_t band = gpr_periodic_band_config_defaults();
    const gpr_local_band_config_t local = gpr_local_band_config_defaults();
    band.verbose = 0;

    // The check that follows a rejection runs a search of its own, and that
    // search consumes both requests, so each request is checked on its own.
    const auto run_cases = [&](const auto& arm, const auto& expect_after) {
        arm();
        EXPECT_EQ(gpr_neb_search_periodic(nullptr, &recorder, handles.atoms,
                                          nullptr, kReactant, kProduct, kCoords,
                                          kInterior, &band, &local),
                  nullptr);
        expect_after();

        arm();
        EXPECT_EQ(gpr_neb_search_periodic_potential(
                      nullptr, kAtomicNrs, nullptr, handles.atoms, kReactant,
                      kProduct, kCoords, kInterior, &band, &local),
                  nullptr);
        expect_after();

        // Rejected inside the search, after the entry's own checks passed.
        gpr_periodic_band_config_t bad = band;
        bad.fmax = -1.0;
        arm();
        EXPECT_EQ(gpr_neb_search_periodic(lj_oracle, &recorder, handles.atoms,
                                          nullptr, kReactant, kProduct, kCoords,
                                          kInterior, &bad, &local),
                  nullptr);
        EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
        expect_after();

        gpr_local_band_config_t bad_local = local;
        bad_local.certificate_step = -1.0;
        arm();
        EXPECT_EQ(
            gpr_neb_search_periodic_potential(
                handles.pot, kAtomicNrs, nullptr, handles.atoms, kReactant,
                kProduct, kCoords, kInterior, &band, &bad_local),
            nullptr);
        EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
        expect_after();
    };

    run_cases([] { ASSERT_EQ(gpr_neb_request_sidpp(0), GPR_SUCCESS); },
              [&] { expect_no_sidpp_request_pending(sidpp); });
    run_cases(
        [] {
            ASSERT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
        },
        [] { expect_certificate_request_pending(); });
}

namespace {

Band periodic_band(bool potential, int initial, int request)
{
    Handles handles;
    Recorder recorder;
    gpr_periodic_band_config_t band = gpr_periodic_band_config_defaults();
    const gpr_local_band_config_t local = gpr_local_band_config_defaults();
    band.initial = initial;
    band.fmax = 1e12;
    band.steps = 1;
    band.verbose = 0;
    request_sidpp(request);
    if (potential)
        return collect(gpr_neb_search_periodic_potential(
            handles.pot, kAtomicNrs, nullptr, handles.atoms, kReactant,
            kProduct, kCoords, kInterior, &band, &local));
    return collect(gpr_neb_search_periodic(lj_oracle, &recorder, handles.atoms,
                                           nullptr, kReactant, kProduct,
                                           kCoords, kInterior, &band, &local));
}

}  // namespace

TEST(CapiNebRequest, SidppRequestHasNoEffectOnAPeriodicBand)
{
    const std::array<int, 3> initials = {GPR_PERIODIC_BAND_LINEAR,
                                         GPR_PERIODIC_BAND_IDPP,
                                         GPR_PERIODIC_BAND_SIDPP};
    for (const bool potential: {false, true}) {
        SCOPED_TRACE(potential ? "gpr_neb_search_periodic_potential"
                               : "gpr_neb_search_periodic");
        std::array<Band, 3> baselines;
        for (std::size_t i = 0; i < initials.size(); ++i) {
            SCOPED_TRACE(initials[i]);
            baselines[i] = periodic_band(potential, initials[i], -1);
            ASSERT_TRUE(baselines[i].ok) << gpr_last_error_message();
            for (const int request: {0, 1}) {
                SCOPED_TRACE(request);
                const Band requested =
                    periodic_band(potential, initials[i], request);
                EXPECT_TRUE(same_band(requested, baselines[i]));
            }
        }
        // The three initializers differ, so the equalities above are not
        // trivially true.
        EXPECT_GT(interior_linf(baselines[0], baselines[1]), 0.1);
        EXPECT_GT(interior_linf(baselines[1], baselines[2]), 0.1);
        EXPECT_GT(interior_linf(baselines[0], baselines[2]), 0.1);
    }
}

namespace {

struct StencilSteps {
    bool found = false;
    bool uniform = true;
    double step = 0.0;
};

// The bowl band lies on the x axis, so every image has y = z = 0 and the
// stencil's displacements along y and z are the only measured geometries
// with a nonzero y or z. Their offsets are the stencil step.
StencilSteps stencil_step(const std::vector<std::vector<double>>& measured)
{
    StencilSteps out;
    for (const auto& geometry: measured) {
        for (std::size_t k = 1; k < geometry.size(); ++k) {
            if (k % 3 == 0) continue;
            const double offset = std::fabs(geometry[k]);
            if (offset == 0.0) continue;
            if (!out.found) {
                out.found = true;
                out.step = offset;
            } else if (std::fabs(offset - out.step) > 1e-12) {
                out.uniform = false;
            }
        }
    }
    return out;
}

StencilSteps periodic_certificate_step(bool potential, double request_step,
                                       double local_step)
{
    Recorder recorder;
    gpr::neb::resetForceStopStencilCache();
    gpr_periodic_band_config_t band = gpr_periodic_band_config_defaults();
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    band.fmax = 10.0;
    band.steps = 8;
    band.verbose = 0;
    local.certificate_step = local_step;
    if (request_step >= 0.0) {
        EXPECT_EQ(gpr_neb_request_index_certificate(1, request_step),
                  GPR_SUCCESS);
    }
    gpr_neb_t path = nullptr;
    if (potential) {
        gpr_potential_t pot = gpr_potential_from_force(bowl_force, &recorder);
        EXPECT_NE(pot, nullptr);
        if (!pot) return {};
        path = gpr_neb_search_periodic_potential(
            pot, kAtomicNrs, nullptr, nullptr, kBowlReactant, kBowlProduct, 3,
            3, &band, &local);
        gpr_potential_destroy(pot);
    } else {
        path = gpr_neb_search_periodic(bowl, &recorder, nullptr, nullptr,
                                       kBowlReactant, kBowlProduct, 3, 3, &band,
                                       &local);
    }
    EXPECT_NE(path, nullptr) << gpr_last_error_message();
    if (!path) return {};
    gpr_neb_report_t report{};
    report.struct_size = sizeof(report);
    EXPECT_EQ(gpr_neb_result_report(path, &report), GPR_SUCCESS);
    gpr_neb_result_destroy(path);
    EXPECT_GT(report.n_certificate_calls, 0);
    const StencilSteps steps = stencil_step(recorder.positions);
    EXPECT_TRUE(steps.uniform);
    return steps;
}

}  // namespace

TEST(CapiNebRequest, PeriodicCertificateRequestStepWinsOverTheLocalStep)
{
    for (const bool potential: {false, true}) {
        SCOPED_TRACE(potential ? "gpr_neb_search_periodic_potential"
                               : "gpr_neb_search_periodic");
        const StencilSteps library =
            periodic_certificate_step(potential, 0.0, 0.0);
        ASSERT_TRUE(library.found);

        // Request alone.
        const StencilSteps request =
            periodic_certificate_step(potential, 0.03, 0.0);
        ASSERT_TRUE(request.found);
        EXPECT_NEAR(request.step, 0.03, 1e-12);

        // The local knob alone: the request leaves the step at 0.
        const StencilSteps local =
            periodic_certificate_step(potential, 0.0, 0.02);
        ASSERT_TRUE(local.found);
        EXPECT_NEAR(local.step, 0.02, 1e-12);

        // Both: the request wins.
        const StencilSteps both =
            periodic_certificate_step(potential, 0.03, 0.02);
        ASSERT_TRUE(both.found);
        EXPECT_NEAR(both.step, 0.03, 1e-12);

        EXPECT_GT(std::fabs(library.step - 0.03), 1e-6);
        EXPECT_GT(std::fabs(library.step - 0.02), 1e-6);
    }
}

TEST(CapiNebRequest, SidppRequestBelongsToTheThreadThatSetIt)
{
    const Band sidpp = reference_band(1);
    const Band idpp = reference_band(0);
    ASSERT_TRUE(sidpp.ok && idpp.ok);

    std::promise<void> armed;
    std::promise<void> other_done;
    Band owner_band;
    Band other_band;
    Band other_after_own_rejection;

    std::thread owner([&] {
        EXPECT_EQ(gpr_neb_request_sidpp(0), GPR_SUCCESS);
        armed.set_value();
        other_done.get_future().wait();
        Handles handles;
        Recorder recorder;
        owner_band =
            collect(accepted_search(Entry::Standard, handles, recorder));
    });
    std::thread other([&] {
        armed.get_future().wait();
        // The owner's request does not reach this thread.
        other_band = reference_band(-1);
        // A request of this thread's own is lost to a rejected search on
        // this thread, and the owner's stays.
        EXPECT_EQ(gpr_neb_request_sidpp(0), GPR_SUCCESS);
        Handles handles;
        Recorder recorder;
        EXPECT_EQ(rejected_search(Entry::Standard, handles, recorder), nullptr);
        other_after_own_rejection = reference_band(-1);
        other_done.set_value();
    });
    other.join();
    owner.join();

    EXPECT_TRUE(same_band(other_band, sidpp));
    EXPECT_TRUE(same_band(other_after_own_rejection, sidpp));
    ASSERT_TRUE(owner_band.ok);
    EXPECT_LT(interior_linf(owner_band, idpp), 1e-9);
}

TEST(CapiNebRequest, IndexCertificateRequestBelongsToTheThreadThatSetIt)
{
    std::promise<void> armed;
    std::promise<void> other_done;
    long owner_calls = -1;
    long other_calls = -1;
    long other_after_own_rejection = -1;

    std::thread owner([&] {
        EXPECT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
        armed.set_value();
        other_done.get_future().wait();
        owner_calls = certificate_calls_of_bowl_search();
    });
    std::thread other([&] {
        armed.get_future().wait();
        other_calls = certificate_calls_of_bowl_search();
        EXPECT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
        Handles handles;
        Recorder recorder;
        EXPECT_EQ(rejected_search(Entry::Standard, handles, recorder), nullptr);
        other_after_own_rejection = certificate_calls_of_bowl_search();
        other_done.set_value();
    });
    other.join();
    owner.join();

    EXPECT_EQ(other_calls, 0);
    EXPECT_GT(other_after_own_rejection, 0);
    EXPECT_GT(owner_calls, 0);
}
