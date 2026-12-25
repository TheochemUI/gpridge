// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// libgpr_engine.so: the learning GP behind the generic rgpot engine C
// ABI. A host that can dlopen a potential plugin --
// eOn through GenericEngineLoader, ASE through the rgpot bindings --
// gets learn-on-the-fly with no loop ownership and no knowledge of
// the GP: it supplies the oracle through the callbacks struct and
// calls force() as usual.

#define RGPOT_ENGINE_BUILD
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "ActiveGP.h"
#include "AotiPackageIsa.h"
#include "NestedEngineOracle.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/capi/gpridge_c.h"
#include "gpr/neb/Session.h"
#include "gpr_engine_curvature.h"
#include "gpridge_version.h"
#include "rgpot_engine_c_abi.h"

#if defined(USE_CAPNP) && __has_include("rgpot/rpc/Potentials.capnp.h")
#define GPR_ENGINE_HAS_POTENTIAL_SPEC 1
#include <capnp/message.h>
#include <capnp/serialize.h>

#include "rgpot/rpc/Potentials.capnp.h"

namespace {

/// Re-serialise one arm of a PotentialSpec as the standalone message the
/// arm's own engine expects. Each engine parses its params struct as the
/// root of a flat message, so a nested reader cannot be handed over
/// directly; it has to be copied into a message of its own.
template <typename Reader, typename Builder>
std::vector<unsigned char> reserialise(Reader src)
{
    capnp::MallocMessageBuilder msg;
    msg.setRoot(src);
    const kj::Array<capnp::word> words = capnp::messageToFlatArray(msg);
    const kj::ArrayPtr<const kj::byte> bytes = words.asBytes();
    return std::vector<unsigned char>(bytes.begin(), bytes.end());
}

/// Which arm the spec carries, and the bytes that arm's engine wants.
/// Returns false with `err` set when the arm has no engine plugin.
bool oracleFromSpec(::PotentialSpec::Reader spec, std::string& library,
                    std::vector<unsigned char>& config, std::string& err)
{
    switch (spec.which()) {
        case ::PotentialSpec::UMA:
            // A package compiled for CPU extensions this host lacks would
            // stop at its first force call with SIGILL.
            try {
                pot::requireAotiPackageRunsOnHost(
                    spec.getUma().getModelPath().cStr());
            } catch (const std::exception& error) {
                err = error.what();
                return false;
            }
            library = pot::engineLibraryForSpecArm("uma");
            config = reserialise<::UmaParams::Reader, ::UmaParams::Builder>(
                spec.getUma());
            return true;
        case ::PotentialSpec::METATOMIC:
            library = pot::engineLibraryForSpecArm("metatomic");
            config =
                reserialise<::MetatomicParams::Reader,
                            ::MetatomicParams::Builder>(spec.getMetatomic());
            return true;
        case ::PotentialSpec::NWCHEM:
            library = pot::engineLibraryForSpecArm("nwchem");
            config =
                reserialise<::NWChemParams::Reader, ::NWChemParams::Builder>(
                    spec.getNwchem());
            return true;
        case ::PotentialSpec::CPMD:
            library = pot::engineLibraryForSpecArm("cpmd");
            config = reserialise<::CPMDParams::Reader, ::CPMDParams::Builder>(
                spec.getCpmd());
            return true;
#ifdef GPR_SCHEMA_HAS_CP2K_CONFIG
        case ::PotentialSpec::CP2K:
            library = pot::engineLibraryForSpecArm("cp2k");
            config = reserialise<::CP2KParams::Reader, ::CP2KParams::Builder>(
                spec.getCp2k());
            return true;
#endif
        case ::PotentialSpec::LAMMPS:
            library = pot::engineLibraryForSpecArm("lammps");
            config =
                reserialise<::LammpsParams::Reader, ::LammpsParams::Builder>(
                    spec.getLammps());
            return true;
        case ::PotentialSpec::BUILTIN: {
            const auto b = spec.getBuiltin();
            library = b.getLibrary().size() > 0
                          ? std::string(b.getLibrary().cStr())
                          : pot::engineLibraryForSpecArm(b.getName().cStr());
            if (library.empty()) {
                err = std::string("oracle arm 'builtin' names '") +
                      b.getName().cStr() +
                      "', which has no engine plugin; give it an explicit "
                      "library path";
                return false;
            }
            config.clear();
            return true;
        }
    }
    err = "oracle spec carries no arm";
    return false;
}

}  // namespace
#endif

namespace {

void set_err(char* errbuf, std::size_t errlen, const char* msg)
{
    if (errbuf == nullptr || errlen == 0) return;
    std::snprintf(errbuf, errlen, "%s", msg != nullptr ? msg : "unknown");
}

bool checked_add_u64(unsigned long long a, unsigned long long b,
                     unsigned long long& out)
{
    if (a > std::numeric_limits<unsigned long long>::max() - b) return false;
    out = a + b;
    return true;
}

bool checked_mul_u64(unsigned long long a, unsigned long long b,
                     unsigned long long& out)
{
    if (a != 0 && b > std::numeric_limits<unsigned long long>::max() / a)
        return false;
    out = a * b;
    return true;
}

bool checked_add_size(std::size_t a, std::size_t b, std::size_t& out)
{
    if (a > std::numeric_limits<std::size_t>::max() - b) return false;
    out = a + b;
    return true;
}

bool checked_mul_size(std::size_t a, std::size_t b, std::size_t& out)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checked_int_count(std::size_t n, int& out)
{
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(n);
    return true;
}

bool gemv_ops(unsigned long long rows, unsigned long long cols,
              unsigned long long& out)
{
    unsigned long long twice = 0;
    if (!checked_mul_u64(cols, 2, twice) || twice == 0) return false;
    return checked_mul_u64(rows, twice - 1, out);
}

bool sexpat_action_ops(std::size_t n_obs, std::size_t n_dof,
                       unsigned long long& out)
{
    const auto n = static_cast<unsigned long long>(n_obs);
    const auto d = static_cast<unsigned long long>(n_dof);
    const unsigned long long atoms = d / 3;
    unsigned long long ops = 0;
    unsigned long long term = 0;
    if (!gemv_ops(n, d, term) || !checked_add_u64(ops, term, ops)) return false;
    if (!gemv_ops(n, d, term) || !checked_add_u64(ops, term, ops)) return false;
    if (!checked_mul_u64(n, 3, term) || !checked_add_u64(ops, term, ops))
        return false;
    if (!checked_add_u64(ops, n, ops)) return false;
    if (!gemv_ops(d, n, term) || !checked_add_u64(ops, term, ops)) return false;
    if (!gemv_ops(d, n, term) || !checked_add_u64(ops, term, ops)) return false;
    if (!checked_add_u64(ops, d, ops)) return false;
    if (!checked_mul_u64(atoms, 3, term) || !checked_add_u64(ops, term, ops))
        return false;
    if (!checked_mul_u64(n, 4, term) || !checked_add_u64(ops, term, ops))
        return false;
    out = ops;
    return true;
}

// A trained mean Hessian that the C API now refuses ("not finite", or
// "unavailable" because the matrix was not finite) used to come back as
// non-finite entries. Callers match the published string.
std::string hessian_predict_failure(const char* detail)
{
    const std::string text = detail != nullptr ? detail : std::string();
    if (text.find("not finite") != std::string::npos ||
        text.find("unavailable") != std::string::npos) {
        return "hessian: gpridge returned a non-finite Hessian";
    }
    return std::string("gpr_model_predict_hessian: ") + text;
}

struct SaddleQuadratic {
    std::vector<double> x;
    double e = 0.0;
    std::vector<double> g;
    std::vector<double> h;

    void energy_gradient(const double* pos, double& e_out,
                         std::vector<double>& g_out) const
    {
        const std::size_t d = x.size();
        std::vector<double> dx(d, 0.0);
        for (std::size_t a = 0; a < d; ++a)
            dx[a] = pos[a] - x[a];
        std::vector<double> hdx(d, 0.0);
        for (std::size_t a = 0; a < d; ++a) {
            double row_sum = 0.0;
            const double* row = h.data() + a * d;
            for (std::size_t b = 0; b < d; ++b)
                row_sum += row[b] * dx[b];
            hdx[a] = row_sum;
        }
        double g_dot_dx = 0.0;
        double dx_dot_hdx = 0.0;
        for (std::size_t a = 0; a < d; ++a) {
            g_dot_dx += g[a] * dx[a];
            dx_dot_hdx += dx[a] * hdx[a];
        }
        e_out = e + g_dot_dx + 0.5 * dx_dot_hdx;
        g_out.resize(d);
        for (std::size_t a = 0; a < d; ++a)
            g_out[a] = g[a] + hdx[a];
    }
};

struct ResidualSession {
    static constexpr std::size_t kEmbedAnchors = 4;
    static constexpr std::size_t kEmbedOffset = 3 * kEmbedAnchors;
    // Heuristic scale multiplier keeping |delta| / L = O(1 / (12 (d + 4))) in
    // the linear regime of the inverse-interatomic-distance feature map.
    static constexpr std::size_t kEmbedScaleFactor = 12;

    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;
    gpr_model_config_t model_cfg{};
    long n_atoms = 0;
    std::size_t n_dof = 0;
    std::size_t model_dof = 0;
    bool embed_coords = false;
    double embed_scale = 0.0;
    std::vector<int> atomic_nrs;
    std::vector<int> atom_types;
    int hill_policy = RGPOT_GPR_HILL_GP;
    int phase = RGPOT_GPR_PHASE_SADDLE;
    SaddleQuadratic saddle;
    std::vector<double> raw_x;
    std::vector<double> rows_x;
    std::vector<double> rows_e;
    std::vector<double> rows_g;
    std::set<std::vector<std::uint64_t>> seen;
    bool stale = false;
    std::size_t training_window = 0;
    bool fixed_refits = false;
    // The factor holds stored rows [fitted_first, fitted_rows). An append
    // can only extend a factor that already starts at row 0.
    std::size_t fitted_first = 0;
    std::size_t fitted_rows = 0;
    unsigned long long epoch = 0;
    void (*model_update)(void*, unsigned long long) = nullptr;
    void* model_update_ctx = nullptr;
    RgpotEngineGprStats stats{};

    ResidualSession()
    {
        stats.struct_size = sizeof(RgpotEngineGprStats);
    }

    // Under RGPOT_GPR_HILL_TRUE the host's oracle answers deriv=2 in the
    // Hill phase. The engine then serves no Hill curvature and keeps the
    // posterior it held entering the phase, so an oracle point it acquires
    // there is not learned. RGPOT_GPR_HILL_GP learns those points and
    // answers the curvature from the posterior.
    bool hill_from_oracle() const
    {
        return phase == RGPOT_GPR_PHASE_HILL &&
               hill_policy == RGPOT_GPR_HILL_TRUE;
    }

    bool refuse_true_hill_curvature(std::string& error_out) const
    {
        if (!hill_from_oracle()) return false;
        error_out =
            "gpr engine: Hill phase under RGPOT_GPR_HILL_TRUE takes "
            "curvature from the oracle";
        return true;
    }

    ~ResidualSession()
    {
        if (model != nullptr) gpr_model_destroy(model);
        if (atoms != nullptr) gpr_atoms_destroy(atoms);
    }

    // Derive the embedding simplex edge length L from all accumulated
    // displacements delta_i = x_i - x_0:
    //   delta_rms = sqrt( (1/n) sum_{i=1}^n ||x_i - x_0||^2 ),
    //   delta_max = max_{i,j} |x_{i,j} - x_{0,j}|,
    //   L = kEmbedScaleFactor * (d + kEmbedAnchors) * (delta_rms + delta_max).
    // Here kEmbedScaleFactor = 12 is a heuristic scale multiplier keeping
    // |delta| / L = O(1 / (12 (d + 4))) in the linear regime of the
    // inverse-interatomic-distance feature map.
    // The embedding is order-invariant, but the trained posterior is NOT,
    // because of pre-existing gpridge row-order dependence.
    static bool derive_embed_scale(const std::vector<double>& x_ts,
                                   const std::vector<double>& raw_x,
                                   std::size_t n_obs, double& scale_out,
                                   std::string& error_out)
    {
        const std::size_t d = x_ts.size();
        if (d == 0 || n_obs == 0 || raw_x.size() < n_obs * d) {
            error_out =
                "gpr engine: cannot derive embedding scale from empty "
                "observations";
            return false;
        }
        double sum_sq = 0.0;
        double max_abs = 0.0;
        for (std::size_t i = 0; i < n_obs; ++i) {
            for (std::size_t j = 0; j < d; ++j) {
                const double delta = raw_x[i * d + j] - x_ts[j];
                if (!std::isfinite(delta)) {
                    error_out =
                        "gpr engine: non-finite coordinate displacement in "
                        "embedding scale";
                    return false;
                }
                sum_sq += delta * delta;
                max_abs = std::max(max_abs, std::abs(delta));
            }
        }
        const double rms = std::sqrt(sum_sq / static_cast<double>(n_obs));
        const double scale =
            static_cast<double>(kEmbedScaleFactor * (d + kEmbedAnchors)) *
            (rms + max_abs);
        if (!std::isfinite(scale) || !(scale > 0.0)) {
            error_out =
                "gpr engine: degenerate coordinate spread; cannot derive "
                "positive embedding scale";
            return false;
        }
        scale_out = scale;
        return true;
    }

    bool init_embedded_atoms(double scale, std::string& error_out)
    {
        const std::size_t n_blocks = (n_dof + 2) / 3;
        const std::size_t total_atoms = kEmbedAnchors + n_blocks;
        std::vector<int> is_frozen(total_atoms, 0);
        for (std::size_t a = 0; a < kEmbedAnchors; ++a) {
            is_frozen[a] = 1;
        }
        std::vector<double> ref_pos(3 * total_atoms, 0.0);
        // Four non-coplanar frozen anchor atoms at (0,0,0), (L,0,0), (0,L,0),
        // (0,0,L) form a 3D simplex so every displacement vector delta = x -
        // x_ts has a unique set of distances to the anchors (no reflection or
        // rotational aliasing in any coordinate).
        ref_pos[3] = scale;
        ref_pos[7] = scale;
        ref_pos[11] = scale;
        for (std::size_t k = 0; k < n_blocks; ++k) {
            const double base = scale * static_cast<double>(k + 1);
            ref_pos[kEmbedOffset + 3 * k] = base;
            ref_pos[kEmbedOffset + 3 * k + 1] = base;
            ref_pos[kEmbedOffset + 3 * k + 2] = base;
        }
        gpr_atoms_config_t acfg =
            gpr_atoms_simple(static_cast<int>(total_atoms));
        acfg.is_frozen = is_frozen.data();
        acfg.positions = ref_pos.data();
        if (!atomic_nrs.empty()) {
            acfg.atomic_nrs = atomic_nrs.data();
            acfg.atom_types = atom_types.data();
        }
        gpr_atoms_t new_atoms = gpr_atoms_create(&acfg);
        if (new_atoms == nullptr) {
            error_out = gpr_last_error();
            return false;
        }
        gpr_model_t new_model = gpr_model_create(GPR_MODEL_GP);
        if (new_model == nullptr) {
            gpr_atoms_destroy(new_atoms);
            error_out = gpr_last_error();
            return false;
        }
        if (gpr_model_init(new_model, &model_cfg, new_atoms) != GPR_SUCCESS) {
            error_out = gpr_last_error();
            gpr_model_destroy(new_model);
            gpr_atoms_destroy(new_atoms);
            return false;
        }
        if (model != nullptr) gpr_model_destroy(model);
        if (atoms != nullptr) gpr_atoms_destroy(atoms);
        atoms = new_atoms;
        model = new_model;
        embed_scale = scale;
        return true;
    }

    // A full train on a different row span must not warm-start from the
    // factor it is replacing. model_cfg already carries the Cholesky
    // switch fixed refits asked for.
    bool reset_cartesian_model(std::string& error_out)
    {
        if (atoms == nullptr) {
            error_out = "gpr engine: Cartesian model has no atoms";
            return false;
        }
        gpr_model_t new_model = gpr_model_create(GPR_MODEL_GP);
        if (new_model == nullptr) {
            error_out = gpr_last_error();
            return false;
        }
        if (gpr_model_init(new_model, &model_cfg, atoms) != GPR_SUCCESS) {
            error_out = gpr_last_error();
            gpr_model_destroy(new_model);
            return false;
        }
        if (model != nullptr) gpr_model_destroy(model);
        model = new_model;
        return true;
    }

    void embed_point(const double* x, double* r_out) const
    {
        if (!embed_coords) {
            std::copy(x, x + n_dof, r_out);
            return;
        }
        std::fill(r_out, r_out + model_dof, 0.0);
        const std::size_t n_blocks = (n_dof + 2) / 3;
        for (std::size_t k = 0; k < n_blocks; ++k) {
            const double base = embed_scale * static_cast<double>(k + 1);
            r_out[3 * k] = base;
            r_out[3 * k + 1] = base;
            r_out[3 * k + 2] = base;
        }
        for (std::size_t j = 0; j < n_dof; ++j) {
            const double delta = x[j] - saddle.x[j];
            r_out[j] += delta;
        }
    }

    void embed_direction(const double* v, double* v_out) const
    {
        if (!embed_coords) {
            std::copy(v, v + n_dof, v_out);
            return;
        }
        std::fill(v_out, v_out + model_dof, 0.0);
        std::copy(v, v + n_dof, v_out);
    }

    void project_vector(const double* v_model, double* v_out) const
    {
        std::copy(v_model, v_model + n_dof, v_out);
    }

    static std::vector<std::uint64_t> bit_key(const double* x, std::size_t d)
    {
        std::vector<std::uint64_t> key(d, 0);
        for (std::size_t i = 0; i < d; ++i) {
            std::uint64_t bits = 0;
            std::memcpy(&bits, x + i, sizeof(double));
            key[i] = bits;
        }
        return key;
    }

    bool learn(const double* xs, std::size_t n, const double* energy,
               const double* gradient, std::string& error_out)
    {
        const std::size_t d = n_dof;
        const std::size_t md = model_dof;
        std::size_t nd = 0;
        if (!checked_mul_size(n, d, nd)) {
            error_out = "gpr engine: learn_points coordinate count overflows";
            return false;
        }
        for (std::size_t i = 0; i < nd; ++i) {
            if (!std::isfinite(xs[i]) || !std::isfinite(gradient[i])) {
                error_out =
                    "gpr engine: learn_points requires finite coordinates and "
                    "gradients";
                return false;
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(energy[i])) {
                error_out = "gpr engine: learn_points requires finite energies";
                return false;
            }
        }
        std::vector<double> g_q;
        std::vector<double> r_emb(md, 0.0);
        std::vector<double> g_emb(md, 0.0);
        std::size_t off = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double* x = xs + off;
            auto key = bit_key(x, d);
            if (seen.find(key) != seen.end()) {
                off += d;
                continue;
            }
            double e_q = 0.0;
            saddle.energy_gradient(x, e_q, g_q);
            // Finite inputs can still overflow the saddle quadratic.
            // Reject the row before it is stored.
            const double e_res = energy[i] - e_q;
            if (!std::isfinite(e_res)) {
                error_out =
                    "gpr engine: learn_points residual energy is not finite";
                return false;
            }
            std::fill(g_emb.begin(), g_emb.end(), 0.0);
            for (std::size_t a = 0; a < d; ++a) {
                const double g_res = gradient[off + a] - g_q[a];
                if (!std::isfinite(g_res)) {
                    error_out =
                        "gpr engine: learn_points residual gradient is not "
                        "finite";
                    return false;
                }
                g_emb[a] = g_res;
            }
            const std::size_t raw_old = raw_x.size();
            const std::size_t x_old = rows_x.size();
            const std::size_t e_old = rows_e.size();
            const std::size_t g_old = rows_g.size();
            try {
                if (embed_coords) {
                    raw_x.insert(raw_x.end(), x, x + d);
                } else {
                    embed_point(x, r_emb.data());
                    rows_x.insert(rows_x.end(), r_emb.begin(), r_emb.end());
                }
                rows_g.insert(rows_g.end(), g_emb.begin(), g_emb.end());
                rows_e.push_back(e_res);
                seen.insert(std::move(key));
            } catch (...) {
                raw_x.resize(raw_old);
                rows_x.resize(x_old);
                rows_e.resize(e_old);
                rows_g.resize(g_old);
                throw;
            }
            off += d;
            ++stats.observations;
            stale = true;
        }
        return true;
    }

    void publish_model_update()
    {
        if (model_update != nullptr) {
            model_update(model_update_ctx, epoch);
        }
    }

    int set_training(std::size_t window, bool fixed, std::string& error_out)
    {
        // Fixed appends extend a dense Cholesky factor, which the HS-SVD
        // backend does not keep; the switch applies from the next full fit.
        if (fixed && !fixed_refits) {
            model_cfg.use_hssvd_backend = GPR_HSSVD_BACKEND_CHOLESKY;
            if (model != nullptr &&
                gpr_model_set_hssvd_backend(
                    model, GPR_HSSVD_BACKEND_CHOLESKY) != GPR_SUCCESS) {
                error_out = std::string("gpr engine: Cholesky backend: ") +
                            gpr_last_error();
                return RGPOT_ENGINE_ERR_EVAL;
            }
        }
        const bool changed = training_window != window || fixed_refits != fixed;
        training_window = window;
        fixed_refits = fixed;
        // A fitted posterior would otherwise ignore the new window until
        // another row arrived. The hint takes effect at the next fit.
        if (changed && !rows_e.empty()) stale = true;
        return RGPOT_ENGINE_OK;
    }

    int fit(std::string& error_out)
    {
        if (!stale) return RGPOT_ENGINE_OK;
        const std::size_t total = rows_e.size();
        const std::size_t md = model_dof;
        const std::size_t first = training_window > 0 && total > training_window
                                      ? total - training_window
                                      : 0;
        // An embedded session re-derives its coordinate map at every full
        // fit, so only a Cartesian posterior can be extended in place.
        // Append only extends a factor that already holds [0, fitted_rows).
        // A windowed factor starts later; opening the window trains the
        // omitted prefix in full.
        if (fixed_refits && training_window == 0 && !embed_coords &&
            fitted_first == 0 && fitted_rows > 0 && fitted_rows < total) {
            const std::size_t from = fitted_rows;
            const std::size_t n_new = total - from;
            int n_new_i = 0;
            int md_i = 0;
            if (!checked_int_count(n_new, n_new_i) ||
                !checked_int_count(md, md_i)) {
                error_out =
                    "gpr engine: observation count does not fit in the C API";
                return RGPOT_ENGINE_ERR_INVALID;
            }
            const int rc = gpr_model_append_fixed_checked(
                model, rows_x.data() + from * md, n_new * md,
                rows_e.data() + from, n_new, rows_g.data() + from * md,
                n_new * md, n_new_i, md_i);
            if (rc == GPR_SUCCESS) {
                ++stats.fixed_appends;
                ++epoch;
                fitted_rows = total;
                stale = false;
                publish_model_update();
                return RGPOT_ENGINE_OK;
            }
            if (rc != GPR_ERR_UNSUPPORTED) {
                error_out = "gpr_model_append_fixed_checked on " +
                            std::to_string(n_new) +
                            " rows: " + gpr_last_error();
                return RGPOT_ENGINE_ERR_EVAL;
            }
        }
        if (fixed_refits && !embed_coords && fitted_rows > 0 &&
            fitted_first != first && !reset_cartesian_model(error_out)) {
            return RGPOT_ENGINE_ERR_EVAL;
        }
        const std::size_t n = total - first;
        if (embed_coords && total > 0) {
            double scale = 0.0;
            if (!derive_embed_scale(saddle.x, raw_x, total, scale, error_out)) {
                return RGPOT_ENGINE_ERR_INVALID;
            }
            if (!init_embedded_atoms(scale, error_out)) {
                return RGPOT_ENGINE_ERR_EVAL;
            }
            rows_x.resize(total * model_dof, 0.0);
            for (std::size_t i = 0; i < total; ++i) {
                embed_point(raw_x.data() + i * n_dof,
                            rows_x.data() + i * model_dof);
            }
        }
        int n_i = 0;
        int md_i = 0;
        if (!checked_int_count(n, n_i) || !checked_int_count(md, md_i)) {
            error_out =
                "gpr engine: observation count does not fit in the C API";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        const int rc = gpr_model_train_checked(
            model, rows_x.data() + first * md, n * md, rows_e.data() + first, n,
            rows_g.data() + first * md, n * md, n_i, md_i);
        if (rc != GPR_SUCCESS) {
            error_out = "gpr_model_train on " + std::to_string(n) +
                        " rows: " + gpr_last_error();
            return RGPOT_ENGINE_ERR_EVAL;
        }
        ++stats.fits;
        ++epoch;
        fitted_first = first;
        fitted_rows = total;
        stale = false;
        publish_model_update();
        return RGPOT_ENGINE_OK;
    }

    int predict(const double* xs, std::size_t n, double* energies,
                double* forces, std::string& error_out)
    {
        const std::size_t d = n_dof;
        const std::size_t md = model_dof;
        std::size_t nd = 0;
        std::size_t nmd = 0;
        if (!checked_mul_size(n, d, nd) || !checked_mul_size(n, md, nmd)) {
            error_out = "gpr engine: predict coordinate count overflows";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        for (std::size_t i = 0; i < nd; ++i) {
            if (!std::isfinite(xs[i])) {
                error_out = "gpr engine: predict requires finite coordinates";
                return RGPOT_ENGINE_ERR_INVALID;
            }
        }
        const int fit_rc = fit(error_out);
        if (fit_rc != RGPOT_ENGINE_OK) return fit_rc;
        std::vector<double> e(n, 0.0);
        std::vector<double> g_model(nmd, 0.0);
        if (!rows_e.empty()) {
            std::vector<double> xs_emb;
            const double* query_ptr = xs;
            if (embed_coords) {
                xs_emb.resize(nmd, 0.0);
                std::size_t off = 0;
                std::size_t moff = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    embed_point(xs + off, xs_emb.data() + moff);
                    off += d;
                    moff += md;
                }
                query_ptr = xs_emb.data();
            }
            constexpr std::size_t kPredictBlock = 64;
            std::size_t start = 0;
            while (start < n) {
                const std::size_t m = std::min(kPredictBlock, n - start);
                std::size_t block = 0;
                std::size_t start_md = 0;
                if (!checked_mul_size(m, md, block) ||
                    !checked_mul_size(start, md, start_md)) {
                    error_out =
                        "gpr engine: predict coordinate count overflows";
                    return RGPOT_ENGINE_ERR_INVALID;
                }
                const int rc = gpr_model_predict_batch_checked(
                    model, query_ptr + start_md, block, e.data() + start, m,
                    g_model.data() + start_md, block, nullptr, 0, nullptr, 0,
                    static_cast<int>(m), static_cast<int>(md));
                if (rc != GPR_SUCCESS) {
                    error_out = std::string("gpr_model_predict_batch: ") +
                                gpr_last_error();
                    return RGPOT_ENGINE_ERR_EVAL;
                }
                start += m;
            }
        }
        std::vector<double> g_q;
        std::vector<double> e_out(n, 0.0);
        std::vector<double> f_out(forces != nullptr ? nd : 0, 0.0);
        std::size_t off = 0;
        std::size_t moff = 0;
        for (std::size_t i = 0; i < n; ++i) {
            double e_q = 0.0;
            saddle.energy_gradient(xs + off, e_q, g_q);
            const double e_tot = e[i] + e_q;
            if (!std::isfinite(e[i]) || !std::isfinite(e_tot)) {
                error_out = "predict: gpridge returned a non-finite energy";
                return RGPOT_ENGINE_ERR_EVAL;
            }
            e_out[i] = e_tot;
            for (std::size_t a = 0; a < d; ++a) {
                const double gm = g_model[moff + a];
                const double f_tot = -(gm + g_q[a]);
                if (!std::isfinite(gm) || !std::isfinite(f_tot)) {
                    error_out =
                        "predict: gpridge returned a non-finite gradient";
                    return RGPOT_ENGINE_ERR_EVAL;
                }
                if (forces != nullptr) {
                    f_out[off + a] = f_tot;
                }
            }
            off += d;
            moff += md;
        }
        std::copy(e_out.begin(), e_out.end(), energies);
        if (forces != nullptr) {
            std::copy(f_out.begin(), f_out.end(), forces);
        }
        stats.gp_predictions += static_cast<unsigned long long>(n);
        return RGPOT_ENGINE_OK;
    }

    int predict_variance(const double* xs, std::size_t xs_len, std::size_t n,
                         double* var_e, std::size_t var_e_len, double* var_g,
                         std::size_t var_g_len, std::string& error_out)
    {
        const std::size_t d = n_dof;
        const std::size_t md = model_dof;
        std::size_t nd = 0;
        std::size_t nmd = 0;
        if (!checked_mul_size(n, d, nd) || !checked_mul_size(n, md, nmd)) {
            error_out = "predict_variance: geometry batch length overflows";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        if (xs == nullptr || var_e == nullptr || var_g == nullptr ||
            xs_len < nd || var_e_len < n || var_g_len < nd) {
            error_out = "predict_variance: geometry batch length";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        for (std::size_t i = 0; i < nd; ++i) {
            if (!std::isfinite(xs[i])) {
                error_out = "predict_variance: a geometry is not finite";
                return RGPOT_ENGINE_ERR_INVALID;
            }
        }
        if (rows_e.empty()) {
            error_out = "predict_variance: the process has no observations";
            return RGPOT_ENGINE_ERR_EVAL;
        }
        const int fit_rc = fit(error_out);
        if (fit_rc != RGPOT_ENGINE_OK) return fit_rc;
        std::vector<double> xs_emb;
        const double* query_ptr = xs;
        if (embed_coords) {
            xs_emb.resize(nmd, 0.0);
            std::size_t off = 0;
            std::size_t moff = 0;
            for (std::size_t i = 0; i < n; ++i) {
                embed_point(xs + off, xs_emb.data() + moff);
                off += d;
                moff += md;
            }
            query_ptr = xs_emb.data();
        }
        std::vector<double> mean_e(n, 0.0);
        std::vector<double> mean_g(nmd, 0.0);
        std::vector<double> var_g_model(nmd, 0.0);
        constexpr std::size_t kPredictBlock = 64;
        std::size_t start = 0;
        while (start < n) {
            const std::size_t m =
                (n - start < kPredictBlock) ? (n - start) : kPredictBlock;
            std::size_t block = 0;
            std::size_t start_md = 0;
            if (!checked_mul_size(m, md, block) ||
                !checked_mul_size(start, md, start_md)) {
                error_out = "predict_variance: geometry batch length overflows";
                return RGPOT_ENGINE_ERR_INVALID;
            }
            const int rc = gpr_model_predict_batch_checked(
                model, query_ptr + start_md, block, mean_e.data() + start, m,
                mean_g.data() + start_md, block, var_e + start, m,
                var_g_model.data() + start_md, block, static_cast<int>(m),
                static_cast<int>(md));
            if (rc != GPR_SUCCESS) {
                error_out = std::string("gpr_model_predict_batch_checked: ") +
                            gpr_last_error();
                return RGPOT_ENGINE_ERR_EVAL;
            }
            start += m;
        }
        std::size_t off = 0;
        std::size_t moff = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(var_e[i]) || var_e[i] < 0.0) {
                error_out =
                    "predict_variance: gpridge returned a negative or "
                    "non-finite variance";
                return RGPOT_ENGINE_ERR_EVAL;
            }
            for (std::size_t a = 0; a < d; ++a) {
                const double vg = var_g_model[moff + a];
                if (!std::isfinite(vg) || vg < 0.0) {
                    error_out =
                        "predict_variance: gpridge returned a negative "
                        "or non-finite variance";
                    return RGPOT_ENGINE_ERR_EVAL;
                }
                var_g[off + a] = vg;
            }
            off += d;
            moff += md;
        }
        return RGPOT_ENGINE_OK;
    }

    int hessian(const double* x, std::size_t x_len, double* h_out,
                std::size_t h_len, std::string& error_out)
    {
        if (refuse_true_hill_curvature(error_out)) {
            return RGPOT_ENGINE_ERR_UNSUPPORTED;
        }
        std::size_t dd = 0;
        if (!checked_mul_size(n_dof, n_dof, dd)) {
            error_out = "gpr engine: hessian coordinate count overflows";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        if (x == nullptr || h_out == nullptr || x_len < n_dof || h_len < dd) {
            error_out = "gpr engine: invalid buffer length for hessian";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        for (std::size_t i = 0; i < n_dof; ++i) {
            if (!std::isfinite(x[i])) {
                error_out = "gpr engine: hessian requires finite coordinates";
                return RGPOT_ENGINE_ERR_INVALID;
            }
        }
        const int fit_rc = fit(error_out);
        if (fit_rc != RGPOT_ENGINE_OK) return fit_rc;
        const std::size_t d = n_dof;
        const std::size_t md = model_dof;
        std::fill(h_out, h_out + dd, 0.0);
        if (!rows_e.empty()) {
            if (!embed_coords) {
                const int rc = gpr_model_predict_hessian_checked(
                    model, x, x_len, h_out, h_len, static_cast<int>(d));
                if (rc != GPR_SUCCESS) {
                    error_out = hessian_predict_failure(gpr_last_error());
                    return RGPOT_ENGINE_ERR_EVAL;
                }
            } else {
                std::vector<double> r_emb(md, 0.0);
                embed_point(x, r_emb.data());
                std::size_t md2 = 0;
                if (!checked_mul_size(md, md, md2)) {
                    error_out =
                        "gpr engine: hessian coordinate count overflows";
                    return RGPOT_ENGINE_ERR_INVALID;
                }
                std::vector<double> h_emb(md2, 0.0);
                const int rc = gpr_model_predict_hessian_checked(
                    model, r_emb.data(), r_emb.size(), h_emb.data(),
                    h_emb.size(), static_cast<int>(md));
                if (rc != GPR_SUCCESS) {
                    error_out = hessian_predict_failure(gpr_last_error());
                    return RGPOT_ENGINE_ERR_EVAL;
                }
                for (std::size_t r = 0; r < d; ++r) {
                    for (std::size_t c = 0; c < d; ++c) {
                        h_out[r * d + c] = h_emb[r * md + c];
                    }
                }
            }
        }
        std::vector<double> h_tot(dd, 0.0);
        for (std::size_t k = 0; k < dd; ++k) {
            const double hk = h_out[k] + saddle.h[k];
            if (!std::isfinite(h_out[k]) || !std::isfinite(hk)) {
                error_out = "hessian: gpridge returned a non-finite Hessian";
                return RGPOT_ENGINE_ERR_EVAL;
            }
            h_tot[k] = hk;
        }
        std::copy(h_tot.begin(), h_tot.end(), h_out);
        ++stats.gp_hessians;
        return RGPOT_ENGINE_OK;
    }

    int prediction_supported(const double* x, std::size_t x_len,
                             int* supported_out, std::string& error_out)
    {
        if (x == nullptr || supported_out == nullptr || x_len < n_dof) {
            error_out =
                "gpr engine: invalid buffer length for prediction_supported";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        for (std::size_t i = 0; i < n_dof; ++i) {
            if (!std::isfinite(x[i])) {
                error_out =
                    "gpr engine: prediction_supported requires finite "
                    "coordinates";
                return RGPOT_ENGINE_ERR_INVALID;
            }
        }
        const int fit_rc = fit(error_out);
        if (fit_rc != RGPOT_ENGINE_OK) return fit_rc;
        if (rows_e.empty()) {
            *supported_out = 1;
            return RGPOT_ENGINE_OK;
        }
        int sup = 0;
        std::vector<double> r_emb;
        const double* query_ptr = x;
        std::size_t query_len = x_len;
        if (embed_coords) {
            r_emb.resize(model_dof, 0.0);
            embed_point(x, r_emb.data());
            query_ptr = r_emb.data();
            query_len = r_emb.size();
        }
        const int rc = gpr_model_prediction_supported_checked(
            model, query_ptr, query_len, static_cast<int>(model_dof), &sup);
        if (rc != GPR_SUCCESS) {
            error_out =
                std::string("gpr_model_prediction_supported_checked: ") +
                gpr_last_error();
            return RGPOT_ENGINE_ERR_EVAL;
        }
        *supported_out = sup;
        return RGPOT_ENGINE_OK;
    }

    int hessian_action(const double* x, std::size_t x_len, const double* v,
                       std::size_t v_len, double* hv_out, std::size_t hv_len,
                       unsigned long long* ops_out, double* scale_out,
                       std::string& error_out)
    {
        if (refuse_true_hill_curvature(error_out)) {
            return RGPOT_ENGINE_ERR_UNSUPPORTED;
        }
        const std::size_t d = n_dof;
        const std::size_t md = model_dof;
        if (x == nullptr || v == nullptr || hv_out == nullptr || x_len < d ||
            v_len < d || hv_len < d) {
            error_out = "gpridge directional length";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        for (std::size_t i = 0; i < d; ++i) {
            if (!std::isfinite(x[i]) || !std::isfinite(v[i])) {
                error_out =
                    "gpr engine: hessian_action requires finite coordinates "
                    "and direction";
                return RGPOT_ENGINE_ERR_INVALID;
            }
        }
        const int fit_rc = fit(error_out);
        if (fit_rc != RGPOT_ENGINE_OK) return fit_rc;

        std::vector<double> hv(d, 0.0);
        unsigned long long ops = 0;
        double scale = 0.0;
        if (!rows_e.empty()) {
            std::vector<double> r_emb;
            std::vector<double> v_emb;
            const double* x_ptr = x;
            std::size_t x_qlen = x_len;
            const double* v_ptr = v;
            std::size_t v_qlen = v_len;
            if (embed_coords) {
                r_emb.resize(md, 0.0);
                v_emb.resize(md, 0.0);
                embed_point(x, r_emb.data());
                embed_direction(v, v_emb.data());
                x_ptr = r_emb.data();
                x_qlen = r_emb.size();
                v_ptr = v_emb.data();
                v_qlen = v_emb.size();
            }
            int supported = 0;
            const int support_rc = gpr_model_prediction_supported_checked(
                model, x_ptr, x_qlen, static_cast<int>(md), &supported);
            if (support_rc != GPR_SUCCESS) {
                error_out =
                    std::string("gpr_model_prediction_supported_checked: ") +
                    gpr_last_error();
                return RGPOT_ENGINE_ERR_EVAL;
            }
            if (supported == 0) {
                error_out =
                    "gpridge prediction query is outside kernel support";
                return RGPOT_ENGINE_ERR_OUTSIDE_SUPPORT;
            }
            std::vector<double> hv_model(md, 0.0);
            const int rc = gpr_model_predict_hessian_action_checked(
                model, x_ptr, x_qlen, v_ptr, v_qlen, hv_model.data(),
                hv_model.size(), static_cast<int>(md));
            if (rc != GPR_SUCCESS) {
                error_out =
                    std::string("gpr_model_predict_hessian_action_checked: ") +
                    gpr_last_error();
                return RGPOT_ENGINE_ERR_EVAL;
            }
            project_vector(hv_model.data(), hv.data());
            for (std::size_t i = 0; i < d; ++i) {
                if (!std::isfinite(hv[i])) {
                    error_out =
                        "hessian_action: gpridge returned a non-finite "
                        "Hessian action";
                    return RGPOT_ENGINE_ERR_EVAL;
                }
            }
            ++stats.gp_hessians;
            unsigned long long action_ops = 0;
            if (!sexpat_action_ops(rows_e.size(), md, action_ops) ||
                !checked_add_u64(ops, action_ops, ops)) {
                error_out = "gpridge directional operation count wrapped";
                return RGPOT_ENGINE_ERR_EVAL;
            }
            for (std::size_t i = 0; i < d; ++i) {
                scale = std::max(scale, std::abs(hv[i]));
            }
        }
        for (std::size_t row = 0; row < d; ++row) {
            double sum = 0.0;
            for (std::size_t column = 0; column < d; ++column) {
                const double term = saddle.h[row * d + column] * v[column];
                sum += term;
                scale = std::max(scale, std::abs(term));
                if (!checked_add_u64(ops, 2, ops)) {
                    error_out = "gpridge directional operation count wrapped";
                    return RGPOT_ENGINE_ERR_EVAL;
                }
            }
            hv[row] += sum;
            scale = std::max(scale, std::abs(hv[row]));
            if (!checked_add_u64(ops, 1, ops)) {
                error_out = "gpridge directional operation count wrapped";
                return RGPOT_ENGINE_ERR_EVAL;
            }
        }
        if (!std::isfinite(scale)) {
            error_out =
                "hessian_action: gpridge returned a non-finite Hessian action";
            return RGPOT_ENGINE_ERR_EVAL;
        }
        for (std::size_t row = 0; row < d; ++row) {
            if (!std::isfinite(hv[row])) {
                error_out =
                    "hessian_action: gpridge returned a non-finite "
                    "Hessian action";
                return RGPOT_ENGINE_ERR_EVAL;
            }
        }
        std::copy(hv.begin(), hv.end(), hv_out);
        if (ops_out != nullptr) *ops_out = ops;
        if (scale_out != nullptr) *scale_out = scale;
        return RGPOT_ENGINE_OK;
    }
};

}  // namespace

struct RgpotEnginePot {
    std::shared_ptr<gpr::neb::ActiveLearningSession> session;
    std::unique_ptr<pot::ActiveGP> surrogate;
    std::unique_ptr<ResidualSession> residual;
    RgpotEngineCallbacks callbacks{};
    bool callbacks_set = false;
    pot::ActiveGP::Config config;
    bool session_configured = false;
    std::string reactant_path;
    // Oracle named by the config rather than registered by the host. A
    // host that cannot call set_callbacks -- eOn's loader does not --
    // still gets a usable engine this way.
    std::unique_ptr<pot::NestedEngineOracle> nested_oracle;
    std::string last_error;
};

namespace {

/// Describe the host's system to the GP.
///
/// The session cannot be configured at create time: the ABI's create
/// call is handed a configuration blob, not a geometry, and the host
/// does not say what it is about to evaluate until it calls force.
/// Every atom is treated as moving, which is what a host asking a
/// potential for forces means by passing them.
void configureSessionForSystem(gpr::neb::ActiveLearningSession& session,
                               long n_atoms, const double* positions,
                               const int* atomic_nrs)
{
    // Index_t is uint32_t. A long n_atoms above that, or above
    // UINT32_MAX/3, truncates or wraps 3*n and sizes positions apart
    // from the per-atom arrays.
    if (n_atoms <= 0 ||
        static_cast<unsigned long long>(n_atoms) >
            static_cast<unsigned long long>(
                std::numeric_limits<gpr::Index_t>::max()) ||
        static_cast<unsigned long long>(n_atoms) >
            static_cast<unsigned long long>(
                std::numeric_limits<gpr::Index_t>::max() / 3)) {
        throw std::invalid_argument(
            "gpr engine: atom count does not fit the model index");
    }
    const gpr::Index_t n = static_cast<gpr::Index_t>(n_atoms);
    std::vector<int> unique_species;
    std::vector<int> species_index(static_cast<std::size_t>(n), 0);
    for (gpr::Index_t i = 0; i < n; ++i) {
        const int z = atomic_nrs != nullptr ? atomic_nrs[i] : 1;
        auto found = std::find(unique_species.begin(), unique_species.end(), z);
        if (found == unique_species.end()) {
            species_index[i] = static_cast<int>(unique_species.size());
            unique_species.push_back(z);
        } else {
            species_index[i] =
                static_cast<int>(std::distance(unique_species.begin(), found));
        }
    }

    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 3 * n);
    for (gpr::Index_t i = 0; i < 3 * n; ++i) {
        const double coordinate = positions != nullptr ? positions[i] : 0.0;
        if (!std::isfinite(coordinate)) {
            throw std::invalid_argument(
                "gpr engine: non-finite position in model setup");
        }
        cfg.positions(0, i) = coordinate;
    }
    cfg.is_frozen.resize(1, n);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n);
    cfg.atomicNrs.resize(1, n);
    cfg.type.resize(1, n);
    for (gpr::Index_t i = 0; i < n; ++i) {
        cfg.id(0, i) = static_cast<int>(i);
        cfg.atomicNrs(0, i) = atomic_nrs != nullptr ? atomic_nrs[i] : 1;
        cfg.type(0, i) = species_index[static_cast<std::size_t>(i)];
    }
    cfg.atoms_mov.resize(n);
    cfg.atoms_mov.type.resize(1, n);
    cfg.atoms_mov.type = cfg.type;
    cfg.atoms_mov.positions.resize(1, 3 * n);
    cfg.atoms_mov.positions = cfg.positions;

    // One pairtype per unordered pair of species present, which is what
    // the covariance function indexes its lengthscales by.
    const gpr::Index_t n_species =
        static_cast<gpr::Index_t>(unique_species.size());
    cfg.pairtype.resize(n_species, n_species);
    cfg.pairtype.setConstant(EMPTY);
    cfg.n_pt = 0;
    aux::ProblemSetUp problem;
    problem.setPairtypeForMovingAtoms(cfg.atoms_mov.type, cfg.n_pt,
                                      cfg.pairtype);

    session.gp_setup = [cfg](gpr::InputParameters& params,
                             gpr::AtomsConfiguration& atoms) {
        atoms = cfg;
        // A default-constructed block has zero noise, zero jitter and no
        // optimizer iterations. The gate is a multiple of the noise, so the
        // model takes the defaults of the drivers.
        gpr::applyGprdDimerDefaults(params);
        params.report_level.value = 0;
    };
    session.initialise();
}

/// Build the surrogate on first use: the oracle only exists once the
/// host has registered its callbacks.
bool ensure_surrogate(RgpotEnginePot* pot, char* errbuf, std::size_t errlen,
                      long n_atoms, const double* positions,
                      const int* atomic_nrs)
{
    if (pot->surrogate) return true;
    if (pot->nested_oracle != nullptr && !pot->callbacks_set) {
        // Config-named oracle: build the surrogate against the engine the
        // spec pointed at, with no host involvement at all. The session
        // still needs this system's atoms before any incorporation;
        // refreshCovarianceCache does nothing until initialise runs.
        if (!pot->session_configured) {
            if (n_atoms <= 0 || positions == nullptr) {
                set_err(errbuf, errlen,
                        "gpr engine: cannot configure the model without a "
                        "system");
                return false;
            }
            try {
                configureSessionForSystem(*pot->session, n_atoms, positions,
                                          atomic_nrs);
                pot->session_configured = true;
            } catch (const std::exception& e) {
                set_err(errbuf, errlen, e.what());
                return false;
            }
        }
        try {
            pot->surrogate = std::make_unique<pot::ActiveGP>(
                pot->session, pot->nested_oracle->asOracle(), pot->config);
        } catch (const std::exception& e) {
            set_err(errbuf, errlen, e.what());
            return false;
        }
        return true;
    }
    if (!pot->callbacks_set || pot->callbacks.oracle == nullptr) {
        set_err(errbuf, errlen,
                "gpr engine: no oracle; call rgpot_engine_set_callbacks first");
        return false;
    }
    if (!pot->session_configured) {
        if (n_atoms <= 0) {
            set_err(errbuf, errlen,
                    "gpr engine: cannot configure the model without a system");
            return false;
        }
        try {
            configureSessionForSystem(*pot->session, n_atoms, positions,
                                      atomic_nrs);
            pot->session_configured = true;
        } catch (const std::exception& e) {
            set_err(errbuf, errlen, e.what());
            return false;
        }
    }
    RgpotEngineCallbacks cb = pot->callbacks;
    auto oracle = [cb](long n_atoms, const double* positions,
                       const int* atomic_nrs, const double* box, double* energy,
                       double* forces) -> int {
        return cb.oracle(cb.ctx, n_atoms, positions, atomic_nrs, forces, energy,
                         box);
    };
    try {
        pot->surrogate = std::make_unique<pot::ActiveGP>(
            pot->session, std::move(oracle), pot->config);
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return false;
    }
    if (cb.on_acquire != nullptr) {
        pot->surrogate->setAcquireHook(
            [cb](pot::ActiveGP::AcquireReason reason) {
                rgpot_engine_acquire_reason r = RGPOT_ACQUIRE_VARIANCE;
                switch (reason) {
                    case pot::ActiveGP::AcquireReason::Certify:
                        r = RGPOT_ACQUIRE_CERTIFY;
                        break;
                    case pot::ActiveGP::AcquireReason::Batch:
                        r = RGPOT_ACQUIRE_BATCH;
                        break;
                    case pot::ActiveGP::AcquireReason::Reject:
                        r = RGPOT_ACQUIRE_REJECT;
                        break;
                    default:
                        break;
                }
                cb.on_acquire(cb.ctx, r);
            });
    }
    if (cb.on_model_update != nullptr) {
        pot->surrogate->setModelUpdateHook(
            [cb](std::uint64_t epoch) { cb.on_model_update(cb.ctx, epoch); });
    }
    return true;
}

bool create_residual_session(RgpotEnginePot* pot, const void* config,
                             std::size_t config_len, char* errbuf,
                             std::size_t errlen)
{
    if (config_len < sizeof(RgpotEngineGprResidualPrior)) {
        set_err(errbuf, errlen,
                "gpr engine: residual prior config shorter than header");
        return false;
    }
    RgpotEngineGprResidualPrior hdr{};
    std::memcpy(&hdr, config, sizeof(hdr));
    if (hdr.version != RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_VERSION) {
        set_err(errbuf, errlen,
                "gpr engine: unsupported residual prior config version");
        return false;
    }
    if (hdr.n_atoms <= 0) {
        set_err(errbuf, errlen,
                "gpr engine: residual prior requires positive n_atoms");
        return false;
    }
    if (hdr.n_coords < 0) {
        set_err(errbuf, errlen,
                "gpr engine: residual prior n_coords must be non-negative");
        return false;
    }
    if (hdr.hill_policy != RGPOT_GPR_HILL_TRUE &&
        hdr.hill_policy != RGPOT_GPR_HILL_GP) {
        set_err(errbuf, errlen, "gpr engine: invalid hill_policy");
        return false;
    }
    if (!std::isfinite(hdr.reference_energy) ||
        !(std::isfinite(hdr.sigma2) && hdr.sigma2 > 0.0) ||
        !(std::isfinite(hdr.jitter_sigma2) && hdr.jitter_sigma2 >= 0.0) ||
        !(std::isfinite(hdr.magn_sigma2) && hdr.magn_sigma2 >= 0.0) ||
        !(std::isfinite(hdr.const_sigma2) && hdr.const_sigma2 >= 0.0) ||
        !std::isfinite(hdr.prior_mu) || !std::isfinite(hdr.prior_nu) ||
        !std::isfinite(hdr.prior_s2) ||
        !(std::isfinite(hdr.tol_func) && hdr.tol_func > 0.0) ||
        !(std::isfinite(hdr.tol_sol) && hdr.tol_sol > 0.0) ||
        !std::isfinite(hdr.tp_hyperprior_a) ||
        !std::isfinite(hdr.tp_hyperprior_b)) {
        set_err(errbuf, errlen,
                "gpr engine: residual prior hyperparameters must be finite");
        return false;
    }
    // Every size below derives from caller-supplied counts, so each product
    // and sum is checked before config_len is compared or payload is read.
    const auto reject_overflow = [&]() {
        set_err(errbuf, errlen,
                "gpr engine: residual prior config size overflows");
        return false;
    };
    std::size_t d = 0;
    if (hdr.n_coords > 0) {
        d = static_cast<std::size_t>(hdr.n_coords);
    } else if (!checked_mul_size(static_cast<std::size_t>(hdr.n_atoms), 3, d)) {
        return reject_overflow();
    }
    if (d == 0) {
        set_err(
            errbuf, errlen,
            "gpr engine: residual prior requires positive coordinate count");
        return false;
    }
    const bool direct_cartesian =
        (d >= 6 && d % 3 == 0 && static_cast<long>(d / 3) == hdr.n_atoms);
    const std::size_t moving_atoms = direct_cartesian
                                         ? static_cast<std::size_t>(hdr.n_atoms)
                                         : d / 3 + (d % 3 != 0 ? 1 : 0);
    std::size_t model_atoms = moving_atoms;
    if (!direct_cartesian &&
        !checked_add_size(moving_atoms, ResidualSession::kEmbedAnchors,
                          model_atoms)) {
        return reject_overflow();
    }
    if (static_cast<std::size_t>(hdr.n_atoms) != model_atoms) {
        set_err(errbuf, errlen,
                "gpr engine: residual prior n_atoms does not match coordinate "
                "layout");
        return false;
    }
    const std::size_t g_doubles = hdr.has_gradient != 0 ? d : 0;
    std::size_t hessian_doubles = 0;
    std::size_t payload_doubles = 0;
    std::size_t payload_bytes = 0;
    std::size_t atomic_nrs_bytes = 0;
    std::size_t expected_bytes = 0;
    if (!checked_mul_size(d, d, hessian_doubles) ||
        !checked_add_size(d, g_doubles, payload_doubles) ||
        !checked_add_size(payload_doubles, hessian_doubles, payload_doubles) ||
        !checked_mul_size(payload_doubles, sizeof(double), payload_bytes) ||
        (hdr.has_atomic_nrs != 0 &&
         !checked_mul_size(model_atoms, sizeof(int), atomic_nrs_bytes)) ||
        !checked_add_size(sizeof(RgpotEngineGprResidualPrior), payload_bytes,
                          expected_bytes) ||
        !checked_add_size(expected_bytes, atomic_nrs_bytes, expected_bytes)) {
        return reject_overflow();
    }
    if (config_len != expected_bytes) {
        set_err(errbuf, errlen,
                "gpr engine: residual prior config length mismatch");
        return false;
    }

    const auto* payload = reinterpret_cast<const double*>(
        static_cast<const unsigned char*>(config) +
        sizeof(RgpotEngineGprResidualPrior));
    for (std::size_t i = 0; i < payload_doubles; ++i) {
        if (!std::isfinite(payload[i])) {
            set_err(errbuf, errlen,
                    "gpr engine: residual prior saddle state must be finite");
            return false;
        }
    }

    auto res = std::make_unique<ResidualSession>();
    res->n_atoms = static_cast<long>(model_atoms);
    res->n_dof = d;
    res->embed_coords = !direct_cartesian;
    res->model_dof = moving_atoms * 3;
    res->hill_policy = hdr.hill_policy;
    res->phase = RGPOT_GPR_PHASE_SADDLE;

    res->saddle.x.assign(payload, payload + d);
    res->saddle.e = hdr.reference_energy;
    if (hdr.has_gradient != 0) {
        res->saddle.g.assign(payload + d, payload + 2 * d);
    } else {
        res->saddle.g.assign(d, 0.0);
    }
    const double* h_ptr = payload + d + g_doubles;
    res->saddle.h.assign(h_ptr, h_ptr + d * d);

    if (hdr.has_atomic_nrs != 0) {
        const auto* z_ptr = reinterpret_cast<const int*>(
            reinterpret_cast<const unsigned char*>(payload) +
            payload_doubles * sizeof(double));
        std::vector<int> unique_species;
        res->atomic_nrs.assign(z_ptr, z_ptr + model_atoms);
        res->atom_types.assign(model_atoms, 0);
        for (std::size_t i = 0; i < model_atoms; ++i) {
            const int z = z_ptr[i];
            if (z <= 0) {
                set_err(errbuf, errlen,
                        "gpr engine: atomic_nrs must be positive");
                return false;
            }
            auto it =
                std::find(unique_species.begin(), unique_species.end(), z);
            if (it == unique_species.end()) {
                res->atom_types[i] = static_cast<int>(unique_species.size());
                unique_species.push_back(z);
            } else {
                res->atom_types[i] =
                    static_cast<int>(std::distance(unique_species.begin(), it));
            }
        }
    }

    gpr_model_config_t mcfg = gpr_model_config_defaults();
    mcfg.sigma2 = hdr.sigma2;
    mcfg.jitter_sigma2 = hdr.jitter_sigma2;
    mcfg.magn_sigma2 = hdr.magn_sigma2;
    mcfg.const_sigma2 = hdr.const_sigma2;
    mcfg.prior_mu = hdr.prior_mu;
    mcfg.prior_nu = hdr.prior_nu;
    mcfg.prior_s2 = hdr.prior_s2;
    mcfg.optim_alg = static_cast<gpridge_alg_t>(hdr.optim_alg);
    mcfg.max_iter = hdr.max_iter;
    mcfg.tol_func = hdr.tol_func;
    mcfg.tol_sol = hdr.tol_sol;
    mcfg.report_level = hdr.report_level;
    mcfg.tp_hyperprior_a = hdr.tp_hyperprior_a;
    mcfg.tp_hyperprior_b = hdr.tp_hyperprior_b;
    mcfg.use_zbl_prior_mean = hdr.use_zbl_prior_mean;
    mcfg.use_ff_prior_mean = hdr.use_ff_prior_mean;
    res->model_cfg = mcfg;

    if (direct_cartesian) {
        if (!res->atomic_nrs.empty()) {
            gpr_atoms_config_t acfg =
                gpr_atoms_simple(static_cast<int>(model_atoms));
            acfg.atomic_nrs = res->atomic_nrs.data();
            acfg.atom_types = res->atom_types.data();
            res->atoms = gpr_atoms_create(&acfg);
        } else {
            res->atoms = gpr_atoms_create_simple(static_cast<int>(model_atoms));
        }
        if (res->atoms == nullptr) {
            set_err(errbuf, errlen, gpr_last_error());
            return false;
        }
        res->model = gpr_model_create(GPR_MODEL_GP);
        if (res->model == nullptr) {
            set_err(errbuf, errlen, gpr_last_error());
            return false;
        }
        if (gpr_model_init(res->model, &res->model_cfg, res->atoms) !=
            GPR_SUCCESS) {
            set_err(errbuf, errlen, gpr_last_error());
            return false;
        }
    }
    pot->residual = std::move(res);
    return true;
}

// Host residual coordinates stay packed n_dof per system. The transform and
// the oracle are promised a cartesian block of 3*nAtoms, so each system is
// copied into the front of a zeroed block of that width.
bool residual_callback_scratch(std::size_t n_atoms, std::size_t n_dof,
                               std::size_t n_sys, const double* packed,
                               std::size_t& cart,
                               std::vector<double>& cartesian,
                               std::string& error_out, bool batch)
{
    std::size_t cart_count = 0;
    if (!checked_mul_size(n_atoms, 3, cart) || cart < n_dof ||
        !checked_mul_size(cart, n_sys, cart_count)) {
        error_out = batch ? "gpr engine: force_batch coordinate count overflows"
                          : "gpr engine: force coordinate count overflows";
        return false;
    }
    cartesian.assign(cart_count, 0.0);
    for (std::size_t s = 0; s < n_sys; ++s) {
        const double* src = packed + s * n_dof;
        double* dst = cartesian.data() + s * cart;
        std::copy(src, src + n_dof, dst);
    }
    return true;
}

void residual_pack_prefix(const std::vector<double>& cartesian,
                          std::size_t n_sys, std::size_t n_dof,
                          std::size_t cart, std::vector<double>& packed)
{
    packed.resize(n_sys * n_dof);
    for (std::size_t s = 0; s < n_sys; ++s) {
        const double* src = cartesian.data() + s * cart;
        std::copy(src, src + n_dof, packed.data() + s * n_dof);
    }
}

bool oracle_sample_finite(const double* energy, const double* forces,
                          std::size_t n_force, std::string& error_out)
{
    if (energy == nullptr || !std::isfinite(*energy)) {
        error_out = "gpr engine: oracle energy is not finite";
        return false;
    }
    if (forces != nullptr) {
        for (std::size_t i = 0; i < n_force; ++i) {
            if (!std::isfinite(forces[i])) {
                error_out = "gpr engine: oracle force is not finite";
                return false;
            }
        }
    }
    return true;
}

std::mutex& engine_error_mutex()
{
    static std::mutex mu;
    return mu;
}

void set_last_error(RgpotEnginePot* pot, const std::string& message)
{
    if (pot == nullptr) return;
    std::lock_guard<std::mutex> lock(engine_error_mutex());
    pot->last_error = message;
}

void clear_last_error(RgpotEnginePot* pot)
{
    if (pot == nullptr) return;
    std::lock_guard<std::mutex> lock(engine_error_mutex());
    pot->last_error.clear();
}

bool published_outputs_finite(const double* energies, std::size_t n_energy,
                              const double* forces, std::size_t n_force,
                              const double* variances, std::size_t n_variance,
                              std::string& error_out)
{
    if (energies != nullptr) {
        for (std::size_t i = 0; i < n_energy; ++i) {
            if (!std::isfinite(energies[i])) {
                error_out = "gpr engine: energy is not finite";
                return false;
            }
        }
    }
    if (forces != nullptr) {
        for (std::size_t i = 0; i < n_force; ++i) {
            if (!std::isfinite(forces[i])) {
                error_out = "gpr engine: force is not finite";
                return false;
            }
        }
    }
    if (variances != nullptr) {
        for (std::size_t i = 0; i < n_variance; ++i) {
            if (!(std::isfinite(variances[i]) && variances[i] >= 0.0)) {
                error_out = "gpr engine: variance is negative or not finite";
                return false;
            }
        }
    }
    return true;
}

}  // namespace

extern "C" {

int rgpot_engine_abi_version(void)
{
    return RGPOT_ENGINE_ABI_VERSION;
}

int rgpot_engine_abi_compatible(const RgpotEngineAbiStamp* stamp)
{
    if (stamp == nullptr) return 0;
    return stamp->abi_major == RGPOT_ENGINE_ABI_VERSION &&
                   stamp->layout_revision == RGPOT_ENGINE_ABI_LAYOUT_REVISION &&
                   RGPOT_ENGINE_ABI_MINOR <= stamp->abi_minor
               ? 1
               : 0;
}

int rgpot_engine_available(void)
{
    return 1;
}

RgpotEnginePot* rgpot_engine_create(const void* config, std::size_t config_len,
                                    char* errbuf, std::size_t errlen)
{
    // The config arm will be a capnp GprParams message whose oracle
    // field is a nested PotentialSpec. Until that schema lands, accept
    // the interim gate struct so a host can at least turn on the
    // convergence certificate; dispatch is on the magic word, so the
    // capnp message can arrive here later without ambiguity. A config
    // that is neither is not silently ignored: a caller that meant to
    // configure the engine and did not would otherwise get a surface
    // that never checks its own convergence claim.
    try {
        auto pot = std::make_unique<RgpotEnginePot>();
        pot->session = std::make_shared<gpr::neb::ActiveLearningSession>();
        if (config != nullptr && config_len > 0) {
            unsigned magic = 0;
            if (config_len >= sizeof(unsigned)) {
                std::memcpy(&magic, config, sizeof(unsigned));
            }
            if (magic == RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_MAGIC) {
                if (!create_residual_session(pot.get(), config, config_len,
                                             errbuf, errlen)) {
                    return nullptr;
                }
                return pot.release();
            }
#ifdef GPR_ENGINE_HAS_POTENTIAL_SPEC
            // A capnp message is word-aligned and a multiple of a word;
            // the interim struct is neither, in general. Dispatch on that
            // before the magic check so a GprParams message is read as
            // one rather than rejected for the wrong size.
            if (config_len % sizeof(capnp::word) == 0 &&
                config_len != sizeof(RgpotEngineGprGate) &&
                magic != RGPOT_ENGINE_GPR_GATE_MAGIC) {
                try {
                    const kj::ArrayPtr<const capnp::word> words(
                        reinterpret_cast<const capnp::word*>(config),
                        config_len / sizeof(capnp::word));
                    capnp::FlatArrayMessageReader reader(words);
                    const auto params = reader.getRoot<::GprParams>();

                    if (params.getSigmaLoFactor() > 0.0)
                        pot->config.sigma_lo_factor = params.getSigmaLoFactor();
                    if (params.getSigmaHiFactor() > 0.0)
                        pot->config.sigma_hi_factor = params.getSigmaHiFactor();
                    pot->config.certify_below_force =
                        params.getCertifyBelowForce();
                    pot->config.refit_training_revisions =
                        params.getRefitTrainingRevisions();
                    if (!(pot->config.sigma_hi_factor >=
                          pot->config.sigma_lo_factor)) {
                        set_err(errbuf, errlen,
                                "gpr engine: need sigmaLoFactor <= "
                                "sigmaHiFactor");
                        return nullptr;
                    }

                    std::string library, oerr;
                    std::vector<unsigned char> ocfg;
                    if (!oracleFromSpec(params.getOracle(), library, ocfg,
                                        oerr)) {
                        set_err(errbuf, errlen,
                                ("gpr engine: " + oerr).c_str());
                        return nullptr;
                    }
                    pot->nested_oracle =
                        pot::NestedEngineOracle::open(library, ocfg, oerr);
                    if (pot->nested_oracle == nullptr) {
                        set_err(errbuf, errlen,
                                ("gpr engine: oracle " + oerr).c_str());
                        return nullptr;
                    }
                    return pot.release();
                } catch (const kj::Exception&) {
                    // A zero-filled buffer is not a Cap'n Proto root. The
                    // KJ exception text includes a process-specific stack, so
                    // malformed wire data receives the stable diagnosis below.
                    // Standard exceptions from GprParams validation and nested
                    // engine construction escape to the outer handler with
                    // their actionable message intact.
                    set_err(errbuf, errlen,
                            "gpr engine: config is neither an "
                            "RgpotEngineGprGate nor a GprParams message");
                    return nullptr;
                }
            }
#endif
            if (config_len != sizeof(RgpotEngineGprGate)) {
                set_err(errbuf, errlen,
                        "gpr engine: config is neither an RgpotEngineGprGate "
                        "nor a GprParams message");
                return nullptr;
            }
            RgpotEngineGprGate gate{};
            std::memcpy(&gate, config, sizeof(gate));
            if (gate.magic != RGPOT_ENGINE_GPR_GATE_MAGIC) {
                set_err(errbuf, errlen, "gpr engine: bad config magic");
                return nullptr;
            }
            if (gate.version != RGPOT_ENGINE_GPR_GATE_VERSION) {
                set_err(errbuf, errlen,
                        "gpr engine: unsupported config "
                        "version");
                return nullptr;
            }
            if (!(gate.sigmaLoFactor > 0.0) || !(gate.sigmaHiFactor > 0.0) ||
                gate.sigmaHiFactor < gate.sigmaLoFactor) {
                set_err(errbuf, errlen,
                        "gpr engine: need 0 < sigmaLoFactor <= sigmaHiFactor");
                return nullptr;
            }
            pot->config.sigma_lo_factor = gate.sigmaLoFactor;
            pot->config.sigma_hi_factor = gate.sigmaHiFactor;
            pot->config.certify_below_force = gate.certifyBelowForce;
            pot->config.refit_training_revisions =
                static_cast<std::uint64_t>(gate.refitTrainingRevisions);
        }
        return pot.release();
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return nullptr;
    }
}

void rgpot_engine_destroy(RgpotEnginePot* pot)
{
    delete pot;
}

int rgpot_engine_set_callbacks(RgpotEnginePot* pot,
                               const RgpotEngineCallbacks* callbacks)
{
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    if (callbacks == nullptr) {
        pot->callbacks = RgpotEngineCallbacks{};
        pot->callbacks_set = false;
        if (pot->residual) {
            pot->residual->model_update = nullptr;
            pot->residual->model_update_ctx = nullptr;
        }
        pot->surrogate.reset();
        clear_last_error(pot);
        return RGPOT_ENGINE_OK;
    }
    if (callbacks->oracle == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    pot->callbacks = *callbacks;
    pot->callbacks_set = true;
    if (pot->residual) {
        pot->residual->model_update = callbacks->on_model_update;
        pot->residual->model_update_ctx = callbacks->ctx;
    }
    pot->surrogate.reset();
    clear_last_error(pot);
    return RGPOT_ENGINE_OK;
}

unsigned long long rgpot_engine_model_state(const RgpotEnginePot* pot)
{
    if (pot == nullptr) return 0;
    if (pot->residual) return pot->residual->epoch;
    if (!pot->surrogate) return 0;
    return pot->surrogate->modelState();
}

size_t rgpot_engine_last_error(const RgpotEnginePot* pot, char* buf, size_t len)
{
    if (pot == nullptr) return 0;
    std::lock_guard<std::mutex> lock(engine_error_mutex());
    const std::size_t full = pot->last_error.size();
    if (buf != nullptr && len > 0) {
        const std::size_t copied = std::min(full, len - 1);
        std::memcpy(buf, pot->last_error.data(), copied);
        buf[copied] = '\0';
    }
    return full;
}

int rgpot_engine_caps(const RgpotEnginePot* pot, RgpotEngineCaps* out)
{
    if (pot == nullptr || out == nullptr || out->size < sizeof(unsigned))
        return RGPOT_ENGINE_ERR_INVALID;
    RgpotEngineCaps caps{};
    caps.size = sizeof(RgpotEngineCaps);
    caps.reentrancy = 1;
    caps.per_image_instances = 0;
    caps.batched = 0;
    caps.periodic = 0;
    caps.stress = 0;
    caps.group_collective = 0;
    caps.orbital_selection = 0;
    caps.orbital_copy = 0;
    caps.analytic_hvp =
        pot->residual != nullptr && !pot->residual->embed_coords ? 1 : 0;
    const unsigned n = out->size < sizeof(RgpotEngineCaps)
                           ? out->size
                           : sizeof(RgpotEngineCaps);
    std::memcpy(out, &caps, n);
    out->size = n;
    return RGPOT_ENGINE_OK;
}

const char* rgpot_engine_name(void)
{
    return "gpr";
}

const char* rgpot_engine_version(void)
{
    return "gpr/" GPRIDGE_VERSION;
}

size_t rgpot_engine_model_digest(const RgpotEnginePot* pot, char* buf,
                                 size_t len)
{
    (void)pot;
    if (buf != nullptr && len > 0) buf[0] = '\0';
    return 0;
}

int rgpot_engine_set_num_threads(RgpotEnginePot* pot, int intra_op,
                                 int inter_op)
{
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    if (intra_op < 1 && inter_op < 1) {
        clear_last_error(pot);
        return RGPOT_ENGINE_OK;
    }
    set_last_error(pot, "gpr engine: backend has no tensor runtime");
    return RGPOT_ENGINE_ERR_UNSUPPORTED;
}

int rgpot_engine_set_charge_spin(RgpotEnginePot* pot, int charge, int spin)
{
    (void)charge;
    if (pot == nullptr || spin < 1) return RGPOT_ENGINE_ERR_INVALID;
    set_last_error(pot, "gpr engine: charge/spin state is unsupported");
    return RGPOT_ENGINE_ERR_UNSUPPORTED;
}

int rgpot_engine_select_orbitals(RgpotEnginePot* pot, long long key)
{
    (void)key;
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    set_last_error(pot, "gpr engine: backend has no orbital selection");
    return RGPOT_ENGINE_ERR_UNSUPPORTED;
}

int rgpot_engine_copy_orbitals(RgpotEnginePot* pot, long long from_key,
                               long long to_key)
{
    (void)from_key;
    (void)to_key;
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    set_last_error(pot, "gpr engine: backend has no orbital copy");
    return RGPOT_ENGINE_ERR_UNSUPPORTED;
}

long rgpot_engine_neighbor_options(const RgpotEnginePot* pot,
                                   RgpotEngineNeighborOptions* opts,
                                   long capacity)
{
    (void)pot;
    (void)opts;
    (void)capacity;
    return 0;
}

int rgpot_engine_hvp(RgpotEnginePot* pot, long nAtoms, const double* positions,
                     const int* atomicNrs, const double* direction,
                     double* hv_out, const double* box)
try {
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    if (!pot->residual) {
        set_last_error(
            pot,
            "gpr engine: analytic HVP requires a configured residual session");
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    if (pot->residual->embed_coords) {
        set_last_error(
            pot, "gpr engine: analytic HVP requires Cartesian coordinates");
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    if (positions == nullptr || atomicNrs == nullptr || direction == nullptr ||
        hv_out == nullptr || box == nullptr || nAtoms <= 0 ||
        nAtoms != pot->residual->n_atoms) {
        set_last_error(pot, "gpr engine: invalid HVP argument");
        return RGPOT_ENGINE_ERR_INVALID;
    }
    for (long i = 0; i < nAtoms; ++i) {
        if (atomicNrs[i] <= 0) {
            set_last_error(pot, "gpr engine: invalid atomic number in HVP");
            return RGPOT_ENGINE_ERR_INVALID;
        }
    }
    const std::size_t d = pot->residual->n_dof;
    std::size_t coord_bytes = 0;
    std::size_t atomic_bytes = 0;
    if (!checked_mul_size(d, sizeof(double), coord_bytes) ||
        !checked_mul_size(static_cast<std::size_t>(nAtoms), sizeof(int),
                          atomic_bytes)) {
        set_last_error(pot, "gpr engine: HVP coordinate count overflows");
        return RGPOT_ENGINE_ERR_INVALID;
    }
    const auto hb = reinterpret_cast<std::uintptr_t>(hv_out);
    const auto bytes = static_cast<std::uintptr_t>(coord_bytes);
    const auto overlaps = [hb, bytes](const void* input,
                                      std::uintptr_t input_bytes) {
        const auto begin = reinterpret_cast<std::uintptr_t>(input);
        return hb < begin + input_bytes && begin < hb + bytes;
    };
    if (overlaps(direction, bytes) || overlaps(positions, bytes) ||
        overlaps(atomicNrs, static_cast<std::uintptr_t>(atomic_bytes)) ||
        overlaps(box, 9 * sizeof(double))) {
        set_last_error(pot, "gpr engine: HVP output overlaps an input buffer");
        return RGPOT_ENGINE_ERR_INVALID;
    }
    std::string err;
    const int rc = pot->residual->hessian_action(
        positions, d, direction, d, hv_out, d, nullptr, nullptr, err);
    if (rc != RGPOT_ENGINE_OK) {
        set_last_error(pot, err);
        return rc;
    }
    clear_last_error(pot);
    return RGPOT_ENGINE_OK;
} catch (const std::bad_alloc&) {
    set_last_error(pot, "gpr engine: HVP coordinate count overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::length_error&) {
    set_last_error(pot, "gpr engine: HVP coordinate count overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::exception& ex) {
    set_last_error(pot, ex.what());
    return RGPOT_ENGINE_ERR_EVAL;
}

int rgpot_engine_gpr_stats(const RgpotEnginePot* pot,
                           RgpotEngineGprStats* stats_out)
{
    if (pot == nullptr || stats_out == nullptr ||
        stats_out->struct_size < sizeof(stats_out->struct_size)) {
        return RGPOT_ENGINE_ERR_INVALID;
    }
    RgpotEngineGprStats current{};
    current.struct_size = sizeof(RgpotEngineGprStats);
    if (pot->residual) {
        current = pot->residual->stats;
    } else if (pot->surrogate) {
        current.true_energy_calls =
            static_cast<unsigned long long>(pot->surrogate->oracleCalls());
        current.true_gradient_calls =
            static_cast<unsigned long long>(pot->surrogate->oracleCalls());
        current.observations =
            static_cast<unsigned long long>(pot->surrogate->trainingSize());
        current.fits = pot->surrogate->modelState();
    }
    const std::size_t room =
        std::min(stats_out->struct_size, sizeof(RgpotEngineGprStats));
    std::memcpy(stats_out, &current, room);
    stats_out->struct_size = room;
    return RGPOT_ENGINE_OK;
}

int rgpot_engine_force(RgpotEnginePot* pot, long nAtoms,
                       const double* positions, const int* atomicNrs,
                       double* forces, double* energy, double* variance,
                       const double* box,
                       rgpot_engine_coord_transform transform,
                       void* transform_user)
try {
    if (pot == nullptr || positions == nullptr || energy == nullptr ||
        nAtoms <= 0) {
        return -1;
    }
    if (pot->residual) {
        if (nAtoms != pot->residual->n_atoms) {
            set_last_error(pot, "gpr engine: nAtoms mismatch with saddle");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        const std::size_t d = pot->residual->n_dof;
        std::size_t cart = 0;
        std::vector<double> R;
        std::string scratch_err;
        if (!residual_callback_scratch(static_cast<std::size_t>(nAtoms), d, 1,
                                       positions, cart, R, scratch_err,
                                       false)) {
            set_last_error(pot, scratch_err);
            return RGPOT_ENGINE_ERR_INVALID;
        }
        std::vector<double> cell(9, 0.0);
        if (box != nullptr) std::copy(box, box + 9, cell.begin());
        if (transform != nullptr) {
            const int rc =
                transform(transform_user, nAtoms, R.data(), cell.data());
            if (rc != 0) return rc;
        }
        std::vector<double> geom;
        residual_pack_prefix(R, 1, d, cart, geom);
        if (pot->residual->phase == RGPOT_GPR_PHASE_SURROGATE) {
            std::string err;
            // Zero would report the surrogate as exact and floor its
            // uncertainty. The energy variance is the posterior's; with no
            // observations the answer is the reference quadratic. Gradient
            // variance stays on rgpot_engine_predict_variance_checked.
            if (variance != nullptr && !pot->residual->rows_e.empty()) {
                std::vector<double> var_g(d);
                const int vrc = pot->residual->predict_variance(
                    geom.data(), d, 1, variance, 1, var_g.data(), d, err);
                if (vrc != RGPOT_ENGINE_OK) {
                    set_last_error(pot, err);
                    return vrc;
                }
            }
            const int rc =
                pot->residual->predict(geom.data(), 1, energy, forces, err);
            if (rc != RGPOT_ENGINE_OK) {
                set_last_error(pot, err);
                return rc;
            }
            if (variance != nullptr && pot->residual->rows_e.empty()) {
                *variance = 0.0;
            }
            clear_last_error(pot);
            return RGPOT_ENGINE_OK;
        }
        if (!pot->callbacks_set || pot->callbacks.oracle == nullptr) {
            set_last_error(
                pot,
                "gpr engine: no oracle; call rgpot_engine_set_callbacks first");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        std::vector<double> f_scratch;
        double* f_oracle = nullptr;
        if (forces != nullptr) {
            f_scratch.assign(cart, 0.0);
            f_oracle = f_scratch.data();
        }
        const int rc = pot->callbacks.oracle(
            pot->callbacks.ctx, nAtoms, R.data(), atomicNrs, f_oracle, energy,
            box != nullptr ? cell.data() : nullptr);
        if (rc != 0) return rc;
        std::string finite_err;
        if (!oracle_sample_finite(energy, f_oracle, cart, finite_err)) {
            set_last_error(pot, finite_err);
            return RGPOT_ENGINE_ERR_INVALID;
        }
        pot->residual->stats.true_energy_calls += 1;
        if (forces != nullptr) {
            pot->residual->stats.true_gradient_calls += 1;
        }
        if (forces != nullptr && !pot->residual->hill_from_oracle()) {
            std::vector<double> grad(d);
            for (std::size_t i = 0; i < d; ++i)
                grad[i] = -f_scratch[i];
            std::string err;
            if (!pot->residual->learn(geom.data(), 1, energy, grad.data(),
                                      err)) {
                set_last_error(pot, err);
                return RGPOT_ENGINE_ERR_INVALID;
            }
        }
        if (forces != nullptr) {
            std::copy(f_scratch.data(), f_scratch.data() + d, forces);
        }
        if (variance != nullptr) *variance = 0.0;
        clear_last_error(pot);
        return RGPOT_ENGINE_OK;
    }
    if (forces == nullptr) return -1;
    char err[512] = {0};
    if (!ensure_surrogate(pot, err, sizeof err, nAtoms, positions, atomicNrs)) {
        set_last_error(pot, err);
        std::fprintf(stderr, "rgpot_engine_force(gpr): %s\n", err);
        return RGPOT_ENGINE_ERR_INVALID;
    }
    const std::size_t n_atoms = static_cast<std::size_t>(nAtoms);
    std::size_t stride = 0;
    if (!checked_mul_size(n_atoms, 3, stride)) {
        set_last_error(pot, "gpr engine: force coordinate count overflows");
        return RGPOT_ENGINE_ERR_INVALID;
    }
    std::vector<double> R(positions, positions + stride);
    std::vector<double> cell(9, 0.0);
    if (box != nullptr) std::copy(box, box + 9, cell.begin());
    if (transform != nullptr) {
        const int rc = transform(transform_user, nAtoms, R.data(), cell.data());
        if (rc != 0) return rc;
    }
    try {
        const int rc = pot->surrogate->force(
            nAtoms, R.data(), atomicNrs, forces, energy, variance,
            box != nullptr ? cell.data() : nullptr);
        if (rc != RGPOT_ENGINE_OK) return rc;
        std::string finite_err;
        if (!published_outputs_finite(energy, 1, forces, stride, variance,
                                      variance != nullptr ? 1 : 0,
                                      finite_err)) {
            set_last_error(pot, finite_err);
            return RGPOT_ENGINE_ERR_EVAL;
        }
        return RGPOT_ENGINE_OK;
    } catch (const std::exception& e) {
        set_last_error(pot, e.what());
        std::fprintf(stderr, "rgpot_engine_force(gpr): %s\n", e.what());
        return RGPOT_ENGINE_ERR_EVAL;
    }
} catch (const std::bad_alloc&) {
    set_last_error(pot, "gpr engine: force coordinate count overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::length_error&) {
    set_last_error(pot, "gpr engine: force coordinate count overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::exception& ex) {
    set_last_error(pot, ex.what());
    std::fprintf(stderr, "rgpot_engine_force(gpr): %s\n", ex.what());
    return RGPOT_ENGINE_ERR_EVAL;
}

int rgpot_engine_force_batch(RgpotEnginePot* pot, long nSystems, long nAtoms,
                             const double* positions, const int* atomicNrs,
                             double* forces, double* energies,
                             double* variances, const double* boxes,
                             rgpot_engine_coord_transform transform,
                             void* transform_user)
try {
    if (pot == nullptr || positions == nullptr || energies == nullptr ||
        nSystems <= 0 || nAtoms <= 0) {
        return -1;
    }
    if (pot->residual) {
        if (nAtoms != pot->residual->n_atoms) {
            set_last_error(pot, "gpr engine: nAtoms mismatch with saddle");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        const std::size_t d = pot->residual->n_dof;
        const std::size_t n_sys = static_cast<std::size_t>(nSystems);
        std::size_t packed = 0;
        std::size_t cell_count = 0;
        if (!checked_mul_size(d, n_sys, packed) ||
            !checked_mul_size(static_cast<std::size_t>(9), n_sys, cell_count)) {
            set_last_error(
                pot, "gpr engine: force_batch coordinate count overflows");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        std::size_t cart = 0;
        std::vector<double> R;
        std::string scratch_err;
        if (!residual_callback_scratch(static_cast<std::size_t>(nAtoms), d,
                                       n_sys, positions, cart, R, scratch_err,
                                       true)) {
            set_last_error(pot, scratch_err);
            return RGPOT_ENGINE_ERR_INVALID;
        }
        std::vector<double> cells(cell_count, 0.0);
        if (boxes != nullptr) {
            std::copy(boxes, boxes + cell_count, cells.begin());
        }
        if (transform != nullptr) {
            std::size_t coord_off = 0;
            std::size_t cell_off = 0;
            for (long s = 0; s < nSystems; ++s) {
                const int rc =
                    transform(transform_user, nAtoms, R.data() + coord_off,
                              cells.data() + cell_off);
                if (rc != 0) return rc;
                coord_off += cart;
                cell_off += 9;
            }
        }
        std::vector<double> geom;
        residual_pack_prefix(R, n_sys, d, cart, geom);
        if (pot->residual->phase == RGPOT_GPR_PHASE_SURROGATE) {
            std::string err;
            // Same variance rule as rgpot_engine_force: a trained posterior
            // reports its energy variance, and an untrained reference is 0.
            if (variances != nullptr && !pot->residual->rows_e.empty()) {
                std::vector<double> var_g(packed);
                const int vrc = pot->residual->predict_variance(
                    geom.data(), packed, n_sys, variances, n_sys, var_g.data(),
                    packed, err);
                if (vrc != RGPOT_ENGINE_OK) {
                    set_last_error(pot, err);
                    return vrc;
                }
            }
            const int rc = pot->residual->predict(geom.data(), n_sys, energies,
                                                  forces, err);
            if (rc != RGPOT_ENGINE_OK) {
                set_last_error(pot, err);
                return rc;
            }
            if (variances != nullptr && pot->residual->rows_e.empty()) {
                std::fill(variances, variances + n_sys, 0.0);
            }
            clear_last_error(pot);
            return RGPOT_ENGINE_OK;
        }
        if (!pot->callbacks_set || pot->callbacks.oracle == nullptr) {
            set_last_error(
                pot,
                "gpr engine: no oracle; call rgpot_engine_set_callbacks first");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        std::vector<double> f_scratch;
        if (forces != nullptr) f_scratch.assign(n_sys * cart, 0.0);
        std::size_t cell_off = 0;
        for (long s = 0; s < nSystems; ++s) {
            const std::size_t coord_off = static_cast<std::size_t>(s) * cart;
            double* f_ptr =
                forces != nullptr ? f_scratch.data() + coord_off : nullptr;
            const double* b_ptr =
                boxes != nullptr ? cells.data() + cell_off : nullptr;
            const int rc = pot->callbacks.oracle(
                pot->callbacks.ctx, nAtoms, R.data() + coord_off, atomicNrs,
                f_ptr, energies + s, b_ptr);
            if (rc != 0) return rc;
            std::string finite_err;
            if (!oracle_sample_finite(energies + s, f_ptr, cart, finite_err)) {
                set_last_error(pot, finite_err);
                return RGPOT_ENGINE_ERR_INVALID;
            }
            cell_off += 9;
        }
        pot->residual->stats.true_energy_calls +=
            static_cast<unsigned long long>(n_sys);
        if (forces != nullptr) {
            pot->residual->stats.true_gradient_calls +=
                static_cast<unsigned long long>(n_sys);
        }
        if (forces != nullptr && !pot->residual->hill_from_oracle()) {
            std::vector<double> grads(packed);
            for (std::size_t s = 0; s < n_sys; ++s) {
                for (std::size_t a = 0; a < d; ++a) {
                    grads[s * d + a] = -f_scratch[s * cart + a];
                }
            }
            std::string err;
            if (!pot->residual->learn(geom.data(), n_sys, energies,
                                      grads.data(), err)) {
                set_last_error(pot, err);
                return RGPOT_ENGINE_ERR_INVALID;
            }
        }
        if (forces != nullptr) {
            for (std::size_t s = 0; s < n_sys; ++s) {
                std::copy(f_scratch.data() + s * cart,
                          f_scratch.data() + s * cart + d, forces + s * d);
            }
        }
        if (variances != nullptr) {
            std::fill(variances, variances + n_sys, 0.0);
        }
        clear_last_error(pot);
        return RGPOT_ENGINE_OK;
    }
    if (forces == nullptr) return -1;
    char err[512] = {0};
    if (!ensure_surrogate(pot, err, sizeof err, nAtoms, positions, atomicNrs)) {
        set_last_error(pot, err);
        std::fprintf(stderr, "rgpot_engine_force_batch(gpr): %s\n", err);
        return RGPOT_ENGINE_ERR_INVALID;
    }
    const std::size_t n_atoms = static_cast<std::size_t>(nAtoms);
    const std::size_t n_sys = static_cast<std::size_t>(nSystems);
    std::size_t stride = 0;
    std::size_t coord_count = 0;
    std::size_t cell_count = 0;
    if (!checked_mul_size(n_atoms, 3, stride) ||
        !checked_mul_size(stride, n_sys, coord_count) ||
        !checked_mul_size(static_cast<std::size_t>(9), n_sys, cell_count)) {
        set_last_error(pot,
                       "gpr engine: force_batch coordinate count overflows");
        return RGPOT_ENGINE_ERR_INVALID;
    }
    std::vector<double> R(positions, positions + coord_count);
    std::vector<double> cells(cell_count, 0.0);
    if (boxes != nullptr) {
        std::copy(boxes, boxes + cell_count, cells.begin());
    }
    if (transform != nullptr) {
        std::size_t coord_off = 0;
        std::size_t cell_off = 0;
        for (long s = 0; s < nSystems; ++s) {
            const int rc =
                transform(transform_user, nAtoms, R.data() + coord_off,
                          cells.data() + cell_off);
            if (rc != 0) return rc;
            coord_off += stride;
            cell_off += 9;
        }
    }
    try {
        const int rc = pot->surrogate->forceBatch(
            nSystems, nAtoms, R.data(), atomicNrs, forces, energies, variances,
            boxes != nullptr ? cells.data() : nullptr);
        if (rc != RGPOT_ENGINE_OK) return rc;
        std::string finite_err;
        if (!published_outputs_finite(
                energies, n_sys, forces, coord_count, variances,
                variances != nullptr ? n_sys : 0, finite_err)) {
            set_last_error(pot, finite_err);
            return RGPOT_ENGINE_ERR_EVAL;
        }
        return RGPOT_ENGINE_OK;
    } catch (const std::exception& e) {
        set_last_error(pot, e.what());
        std::fprintf(stderr, "rgpot_engine_force_batch(gpr): %s\n", e.what());
        return RGPOT_ENGINE_ERR_EVAL;
    }
} catch (const std::bad_alloc&) {
    set_last_error(pot, "gpr engine: force_batch coordinate count overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::length_error&) {
    set_last_error(pot, "gpr engine: force_batch coordinate count overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::exception& ex) {
    set_last_error(pot, ex.what());
    std::fprintf(stderr, "rgpot_engine_force_batch(gpr): %s\n", ex.what());
    return RGPOT_ENGINE_ERR_EVAL;
}

int rgpot_engine_hessian_checked(RgpotEnginePot* pot, long nAtoms,
                                 const double* positions, size_t positions_len,
                                 const int* atomicNrs, double* hessian_out,
                                 size_t hessian_len, const double* box)
try {
    (void)atomicNrs;
    (void)box;
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    if (pot->residual) {
        if (nAtoms != pot->residual->n_atoms) {
            set_last_error(pot, "gpr engine: nAtoms mismatch with saddle");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        std::string err;
        const int rc = pot->residual->hessian(positions, positions_len,
                                              hessian_out, hessian_len, err);
        if (rc != RGPOT_ENGINE_OK) {
            set_last_error(pot, err);
            return rc;
        }
        clear_last_error(pot);
        return RGPOT_ENGINE_OK;
    }
    set_last_error(pot,
                   "gpr engine: dense Hessian requires a configured session");
    return RGPOT_ENGINE_ERR_UNSUPPORTED;
} catch (const std::bad_alloc&) {
    set_last_error(pot, "gpr engine: size overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::length_error&) {
    set_last_error(pot, "gpr engine: size overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::exception& ex) {
    set_last_error(pot, ex.what());
    return RGPOT_ENGINE_ERR_EVAL;
}

int rgpot_engine_hessian_action_checked(
    RgpotEnginePot* pot, long nAtoms, const double* positions,
    size_t positions_len, const int* atomicNrs, const double* direction,
    size_t direction_len, double* hv_out, size_t hv_len, const double* box,
    unsigned long long* ops_out, double* scale_out)
try {
    (void)atomicNrs;
    (void)box;
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    if (pot->residual) {
        if (nAtoms != pot->residual->n_atoms) {
            set_last_error(pot, "gpr engine: nAtoms mismatch with saddle");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        std::string err;
        const int rc = pot->residual->hessian_action(
            positions, positions_len, direction, direction_len, hv_out, hv_len,
            ops_out, scale_out, err);
        if (rc != RGPOT_ENGINE_OK) {
            set_last_error(pot, err);
            return rc;
        }
        clear_last_error(pot);
        return RGPOT_ENGINE_OK;
    }
    set_last_error(pot,
                   "gpr engine: Hessian action requires a configured session");
    return RGPOT_ENGINE_ERR_UNSUPPORTED;
} catch (const std::bad_alloc&) {
    set_last_error(pot, "gpr engine: size overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::length_error&) {
    set_last_error(pot, "gpr engine: size overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::exception& ex) {
    set_last_error(pot, ex.what());
    return RGPOT_ENGINE_ERR_EVAL;
}

int rgpot_engine_prediction_supported_checked(RgpotEnginePot* pot, long nAtoms,
                                              const double* positions,
                                              size_t positions_len,
                                              const int* atomicNrs,
                                              const double* box,
                                              int* supported_out)
try {
    (void)atomicNrs;
    (void)box;
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    if (pot->residual) {
        if (nAtoms != pot->residual->n_atoms) {
            set_last_error(pot, "gpr engine: nAtoms mismatch with saddle");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        std::string err;
        const int rc = pot->residual->prediction_supported(
            positions, positions_len, supported_out, err);
        if (rc != RGPOT_ENGINE_OK) {
            set_last_error(pot, err);
            return rc;
        }
        clear_last_error(pot);
        return RGPOT_ENGINE_OK;
    }
    set_last_error(
        pot,
        "gpr engine: prediction support query requires a configured session");
    return RGPOT_ENGINE_ERR_UNSUPPORTED;
} catch (const std::bad_alloc&) {
    set_last_error(pot, "gpr engine: size overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::length_error&) {
    set_last_error(pot, "gpr engine: size overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::exception& ex) {
    set_last_error(pot, ex.what());
    return RGPOT_ENGINE_ERR_EVAL;
}

int rgpot_engine_predict_variance_checked(
    RgpotEnginePot* pot, long nSystems, long nAtoms, const double* positions,
    size_t positions_len, const int* atomicNrs, double* var_energy_out,
    size_t var_energy_len, double* var_gradient_out, size_t var_gradient_len,
    const double* boxes)
try {
    (void)atomicNrs;
    (void)boxes;
    if (pot == nullptr || nSystems < 0) return RGPOT_ENGINE_ERR_INVALID;
    if (pot->residual) {
        if (nAtoms != pot->residual->n_atoms) {
            set_last_error(pot, "gpr engine: nAtoms mismatch with saddle");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        const std::size_t n_sys = static_cast<std::size_t>(nSystems);
        std::size_t coord_count = 0;
        std::size_t model_count = 0;
        if (!checked_mul_size(n_sys, pot->residual->n_dof, coord_count) ||
            !checked_mul_size(n_sys, pot->residual->model_dof, model_count)) {
            set_last_error(pot,
                           "predict_variance: geometry batch length overflows");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        (void)coord_count;
        (void)model_count;
        std::string err;
        const int rc = pot->residual->predict_variance(
            positions, positions_len, n_sys, var_energy_out, var_energy_len,
            var_gradient_out, var_gradient_len, err);
        if (rc != RGPOT_ENGINE_OK) {
            set_last_error(pot, err);
            return rc;
        }
        clear_last_error(pot);
        return RGPOT_ENGINE_OK;
    }
    set_last_error(
        pot, "gpr engine: predict_variance requires a configured session");
    return RGPOT_ENGINE_ERR_UNSUPPORTED;
} catch (const std::bad_alloc&) {
    set_last_error(pot, "predict_variance: geometry batch length overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::length_error&) {
    set_last_error(pot, "predict_variance: geometry batch length overflows");
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::exception& ex) {
    set_last_error(pot, ex.what());
    return RGPOT_ENGINE_ERR_EVAL;
}

int rgpot_engine_hint(RgpotEnginePot* pot, const void* msg, std::size_t msg_len,
                      char* errbuf, std::size_t errlen)
try {
    if (pot == nullptr) {
        set_err(errbuf, errlen, "gpr engine: null potential");
        return -1;
    }
    if (pot->residual) {
        if (msg == nullptr || msg_len == 0) {
            std::string err;
            const int rc = pot->residual->fit(err);
            if (rc != RGPOT_ENGINE_OK) {
                set_last_error(pot, err);
                set_err(errbuf, errlen, err.c_str());
            }
            return rc;
        }
        if (msg_len < sizeof(RgpotEngineGprHint)) {
            set_err(errbuf, errlen, "gpr engine: hint shorter than header");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        RgpotEngineGprHint hint{};
        std::memcpy(&hint, msg, sizeof(hint));
        if (hint.magic != RGPOT_ENGINE_GPR_HINT_MAGIC ||
            hint.version != RGPOT_ENGINE_GPR_HINT_VERSION) {
            set_err(errbuf, errlen,
                    "gpr engine: invalid hint magic or version");
            return RGPOT_ENGINE_ERR_INVALID;
        }
        if (hint.kind == RGPOT_ENGINE_GPR_HINT_INCORPORATE) {
            std::string err;
            const int rc = pot->residual->fit(err);
            if (rc != RGPOT_ENGINE_OK) {
                set_last_error(pot, err);
                set_err(errbuf, errlen, err.c_str());
            }
            return rc;
        }
        if (hint.kind == RGPOT_ENGINE_GPR_HINT_SET_PHASE) {
            if (hint.phase < RGPOT_GPR_PHASE_SADDLE ||
                hint.phase > RGPOT_GPR_PHASE_SURROGATE) {
                set_err(errbuf, errlen, "gpr engine: invalid phase in hint");
                return RGPOT_ENGINE_ERR_INVALID;
            }
            pot->residual->phase = hint.phase;
            return RGPOT_ENGINE_OK;
        }
        if (hint.kind == RGPOT_ENGINE_GPR_HINT_LEARN_POINTS) {
            if (hint.n_points < 0 || static_cast<std::size_t>(hint.n_coords) !=
                                         pot->residual->n_dof) {
                set_err(errbuf, errlen,
                        "gpr engine: invalid LEARN_POINTS dimensions");
                return RGPOT_ENGINE_ERR_INVALID;
            }
            const auto n = static_cast<std::size_t>(hint.n_points);
            const std::size_t d = pot->residual->n_dof;
            std::size_t nd = 0;
            std::size_t doubles = 0;
            std::size_t expected = 0;
            if (!checked_mul_size(n, d, nd) ||
                !checked_mul_size(nd, 2, doubles) ||
                !checked_add_size(doubles, n, doubles) ||
                !checked_mul_size(doubles, sizeof(double), expected) ||
                !checked_add_size(expected, sizeof(RgpotEngineGprHint),
                                  expected)) {
                set_err(errbuf, errlen,
                        "gpr engine: LEARN_POINTS payload size overflows");
                return RGPOT_ENGINE_ERR_INVALID;
            }
            if (msg_len != expected) {
                set_err(errbuf, errlen,
                        "gpr engine: LEARN_POINTS payload size mismatch");
                return RGPOT_ENGINE_ERR_INVALID;
            }
            if (n > 0) {
                const auto* data = reinterpret_cast<const double*>(
                    static_cast<const unsigned char*>(msg) +
                    sizeof(RgpotEngineGprHint));
                const double* xs = data;
                const double* es = data + nd;
                const double* gs = data + nd + n;
                std::string err;
                if (!pot->residual->learn(xs, n, es, gs, err)) {
                    set_last_error(pot, err);
                    set_err(errbuf, errlen, err.c_str());
                    return RGPOT_ENGINE_ERR_INVALID;
                }
            }
            return RGPOT_ENGINE_OK;
        }
        if (hint.kind == RGPOT_ENGINE_GPR_HINT_SET_TRAINING) {
            if (hint.n_points < 0 || (hint.phase != 0 && hint.phase != 1)) {
                set_err(errbuf, errlen,
                        "gpr engine: invalid SET_TRAINING arguments");
                return RGPOT_ENGINE_ERR_INVALID;
            }
            std::string err;
            const int rc = pot->residual->set_training(
                static_cast<std::size_t>(hint.n_points), hint.phase == 1, err);
            if (rc != RGPOT_ENGINE_OK) {
                set_last_error(pot, err);
                set_err(errbuf, errlen, err.c_str());
            }
            return rc;
        }
        if (hint.kind == RGPOT_ENGINE_GPR_HINT_RECORD_TRUE_CALLS) {
            if (hint.n_points < 0 || hint.phase < 0 || hint.phase > 2) {
                set_err(errbuf, errlen,
                        "gpr engine: invalid RECORD_TRUE_CALLS arguments");
                return RGPOT_ENGINE_ERR_INVALID;
            }
            const auto count = static_cast<unsigned long long>(hint.n_points);
            pot->residual->stats.true_energy_calls += count;
            if (hint.phase >= 1) {
                pot->residual->stats.true_gradient_calls += count;
            }
            if (hint.phase >= 2) {
                pot->residual->stats.true_hessian_calls += count;
            }
            return RGPOT_ENGINE_OK;
        }
        set_err(errbuf, errlen, "gpr engine: unknown hint kind");
        return RGPOT_ENGINE_ERR_INVALID;
    }
    // The hint arm is the host-initiated incorporation boundary. The
    // capnp payload is reserved for tunables; an empty hint means
    // "incorporate now".
    (void)msg;
    (void)msg_len;
    if (!pot->surrogate) return 0;
    try {
        pot->surrogate->incorporate();
        return 0;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return RGPOT_ENGINE_ERR_EVAL;
    }
} catch (const std::bad_alloc&) {
    const char* overflow = "gpr engine: size overflows";
    set_last_error(pot, overflow);
    set_err(errbuf, errlen, overflow);
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::length_error&) {
    const char* overflow = "gpr engine: size overflows";
    set_last_error(pot, overflow);
    set_err(errbuf, errlen, overflow);
    return RGPOT_ENGINE_ERR_INVALID;
} catch (const std::exception& ex) {
    set_last_error(pot, ex.what());
    set_err(errbuf, errlen, ex.what());
    return RGPOT_ENGINE_ERR_EVAL;
}

}  // extern "C"
