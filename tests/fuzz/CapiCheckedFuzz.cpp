// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"

namespace {

constexpr int kAtoms = 2;
constexpr int kCoords = 3 * kAtoms;
constexpr int kObs = 4;
constexpr int kQueries = 2;
using ModelRecord = std::remove_pointer_t<gpr_model_t>;

class ByteStream {
public:
    ByteStream(const std::uint8_t* data, std::size_t size)
        : data_(data), size_(size)
    {
    }

    [[nodiscard]] std::uint8_t nextByte() noexcept
    {
        if (size_ == 0) return 0;
        const std::uint8_t out = data_[offset_ % size_];
        ++offset_;
        return out;
    }

    [[nodiscard]] bool nextBool() noexcept
    {
        return (nextByte() & 1U) != 0;
    }

    [[nodiscard]] int nextChoice(int n) noexcept
    {
        return n > 0
                   ? static_cast<int>(nextByte() % static_cast<std::uint8_t>(n))
                   : 0;
    }

private:
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t offset_ = 0;
};

double nextDouble(ByteStream& bytes) noexcept
{
    std::uint64_t bits = 0ULL;
    for (int i = 0; i < 8; ++i)
        bits |= static_cast<std::uint64_t>(bytes.nextByte()) << (8 * i);

    switch (bytes.nextChoice(8)) {
        case 0:
            return std::numeric_limits<double>::quiet_NaN();
        case 1:
            return std::numeric_limits<double>::infinity();
        case 2:
            return -std::numeric_limits<double>::infinity();
        default:
            return std::bit_cast<double>(bits);
    }
}

template <std::size_t N>
void fillArray(double (&out)[N], ByteStream& bytes) noexcept
{
    for (double& value: out)
        value = nextDouble(bytes);
}

int pickExtent(ByteStream& bytes, int positive_default) noexcept
{
    static constexpr int kCandidates[] = {
        -8, -2, -1, 0, 1, 2, 3, 4, 6, 8, 16,
    };
    if (bytes.nextBool()) return positive_default;
    return kCandidates[bytes.nextChoice(
        static_cast<int>(sizeof(kCandidates) / sizeof(kCandidates[0])))];
}

long long checkedNeed(int rows, int cols) noexcept
{
    return (rows > 0 && cols > 0) ? static_cast<long long>(rows) * cols : -1;
}

std::size_t pickLen(ByteStream& bytes, long long need,
                    std::size_t capacity) noexcept
{
    const std::size_t exact =
        need > 0 ? static_cast<std::size_t>(need) : static_cast<std::size_t>(0);
    std::size_t requested = 0;
    switch (bytes.nextChoice(8)) {
        case 0:
            requested = 0;
            break;
        case 1:
            requested = exact;
            break;
        case 2:
            requested = exact > 0 ? exact - 1 : 0;
            break;
        case 3:
            requested = exact + 1;
            break;
        case 4:
            requested = exact + 8;
            break;
        default:
            requested = static_cast<std::size_t>(bytes.nextByte());
            break;
    }
    return std::min(requested, capacity);
}

template <typename T>
T* maybeNull(T* ptr, ByteStream& bytes) noexcept
{
    return bytes.nextBool() ? ptr : nullptr;
}

[[noreturn]] void failInit(const char* step) noexcept
{
    const char* err = gpr_last_error();
    std::fprintf(stderr, "CapiCheckedFuzz: %s failed: %s\n", step,
                 (err && err[0] != '\0') ? err : "(no error message)");
    std::fflush(stderr);
    std::abort();
}

void fillLJFixture(double* R, double* E, double* G)
{
    for (int obs = 0; obs < kObs; ++obs) {
        double* row = R + obs * kCoords;
        std::memset(row, 0, static_cast<std::size_t>(kCoords) * sizeof(double));
        row[3] = 1.0 + 0.15 * obs;
        row[4] = 0.05 * obs;
        if (gpr_potential_lj(row, kAtoms, 1.0, 1.0, &E[obs],
                             G + obs * kCoords) != GPR_SUCCESS) {
            failInit("gpr_potential_lj");
        }
    }
}

class StaticModels {
public:
    StaticModels()
    {
        atoms_ = gpr_atoms_create_simple(kAtoms);
        if (!atoms_) failInit("gpr_atoms_create_simple");

        gpr_model_config_t cfg = gpr_model_config_defaults();
        cfg.max_iter = 8;

        trained_ = gpr_model_create(GPR_MODEL_GP);
        if (!trained_) failInit("gpr_model_create(trained)");
        untrained_ = gpr_model_create(GPR_MODEL_GP);
        if (!untrained_) failInit("gpr_model_create(untrained)");
        if (gpr_model_init(trained_, &cfg, atoms_) != GPR_SUCCESS) {
            failInit("gpr_model_init(trained)");
        }
        if (gpr_model_init(untrained_, &cfg, atoms_) != GPR_SUCCESS) {
            failInit("gpr_model_init(untrained)");
        }

        double R[kObs * kCoords], E[kObs], G[kObs * kCoords];
        fillLJFixture(R, E, G);
        if (gpr_model_train(trained_, R, E, G, kObs, kCoords) != GPR_SUCCESS) {
            failInit("gpr_model_train(trained)");
        }
        ready_ = true;
    }

    ~StaticModels()
    {
        if (trained_) gpr_model_destroy(trained_);
        if (untrained_) gpr_model_destroy(untrained_);
        if (atoms_) gpr_atoms_destroy(atoms_);
    }

    [[nodiscard]] bool ready() const noexcept
    {
        return ready_;
    }

    [[nodiscard]] gpr_model_t trained() const noexcept
    {
        return trained_;
    }

    [[nodiscard]] gpr_model_t untrained() const noexcept
    {
        return untrained_;
    }

    [[nodiscard]] gpr_atoms_t atoms() const noexcept
    {
        return atoms_;
    }

private:
    gpr_atoms_t atoms_ = nullptr;
    gpr_model_t trained_ = nullptr;
    gpr_model_t untrained_ = nullptr;
    bool ready_ = false;
};

const StaticModels& fixtureModels()
{
    static const StaticModels models;
    return models;
}

gpr_model_t buildInitializedModel(gpr_atoms_t atoms)
{
    if (!atoms) failInit("buildInitializedModel(null atoms)");
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    if (!model) failInit("gpr_model_create");
    gpr_model_config_t cfg = gpr_model_config_defaults();
    cfg.max_iter = 8;
    if (gpr_model_init(model, &cfg, atoms) != GPR_SUCCESS) {
        failInit("gpr_model_init");
    }
    return model;
}

gpr_model_t buildTrainedModel(gpr_atoms_t atoms)
{
    gpr_model_t model = buildInitializedModel(atoms);
    double R[kObs * kCoords], E[kObs], G[kObs * kCoords];
    fillLJFixture(R, E, G);
    if (gpr_model_train(model, R, E, G, kObs, kCoords) != GPR_SUCCESS) {
        failInit("gpr_model_train");
    }
    return model;
}

void fuzzTrainChecked(ByteStream& bytes, const StaticModels& models)
{
    std::unique_ptr<ModelRecord, decltype(&gpr_model_destroy)> model(
        buildInitializedModel(models.atoms()), gpr_model_destroy);
    double R[3 * kObs * kCoords], E[3 * kObs], G[3 * kObs * kCoords];
    fillArray(R, bytes);
    fillArray(E, bytes);
    fillArray(G, bytes);

    int n_obs = pickExtent(bytes, kObs);
    int n_coords = pickExtent(bytes, kCoords);
    const long long grid = checkedNeed(n_obs, n_coords);
    const std::size_t R_len = pickLen(bytes, grid, sizeof(R) / sizeof(double));
    const std::size_t E_len =
        pickLen(bytes, n_obs > 0 ? n_obs : -1, sizeof(E) / sizeof(double));
    const std::size_t G_len = pickLen(bytes, grid, sizeof(G) / sizeof(double));

    (void)gpr_model_train_checked(bytes.nextBool() ? model.get() : nullptr,
                                  maybeNull(R, bytes), R_len,
                                  maybeNull(E, bytes), E_len,
                                  maybeNull(G, bytes), G_len, n_obs, n_coords);
}

void fuzzUpdateChecked(ByteStream& bytes, const StaticModels& models)
{
    std::unique_ptr<ModelRecord, decltype(&gpr_model_destroy)> trained(
        buildTrainedModel(models.atoms()), gpr_model_destroy);
    double R_new[4 * kCoords], E_new[4], G_new[4 * kCoords];
    fillArray(R_new, bytes);
    fillArray(E_new, bytes);
    fillArray(G_new, bytes);

    int n_new = pickExtent(bytes, 1);
    int n_coords = pickExtent(bytes, kCoords);
    const long long grid = checkedNeed(n_new, n_coords);
    const std::size_t R_len =
        pickLen(bytes, grid, sizeof(R_new) / sizeof(double));
    const std::size_t E_len =
        pickLen(bytes, n_new > 0 ? n_new : -1, sizeof(E_new) / sizeof(double));
    const std::size_t G_len =
        pickLen(bytes, grid, sizeof(G_new) / sizeof(double));

    gpr_model_t model = nullptr;
    switch (bytes.nextChoice(3)) {
        case 0:
            model = nullptr;
            break;
        case 1:
            model = models.untrained();
            break;
        default:
            model = trained.get();
            break;
    }
    (void)gpr_model_update_checked(
        model, maybeNull(R_new, bytes), R_len, maybeNull(E_new, bytes), E_len,
        maybeNull(G_new, bytes), G_len, n_new, n_coords);
}

gpr_model_t pickPredictionModel(ByteStream& bytes, const StaticModels& models)
{
    switch (bytes.nextChoice(3)) {
        case 0:
            return nullptr;
        case 1:
            return models.untrained();
        default:
            return models.trained();
    }
}

void fuzzPredictChecked(ByteStream& bytes, const StaticModels& models)
{
    double query[2 * kCoords], E_out = 0.0, G_out[2 * kCoords];
    fillArray(query, bytes);
    fillArray(G_out, bytes);
    const int n_coords = pickExtent(bytes, kCoords);
    const long long need = n_coords > 0 ? n_coords : -1;

    (void)gpr_model_predict_checked(
        pickPredictionModel(bytes, models), maybeNull(query, bytes),
        pickLen(bytes, need, sizeof(query) / sizeof(double)),
        maybeNull(&E_out, bytes), maybeNull(G_out, bytes),
        pickLen(bytes, need, sizeof(G_out) / sizeof(double)), n_coords);
}

void fuzzPredictVarianceChecked(ByteStream& bytes, const StaticModels& models)
{
    double query[2 * kCoords], var_E = 0.0, var_G[2 * kCoords];
    fillArray(query, bytes);
    fillArray(var_G, bytes);
    const int n_coords = pickExtent(bytes, kCoords);
    const long long need = n_coords > 0 ? n_coords : -1;

    (void)gpr_model_predict_variance_checked(
        pickPredictionModel(bytes, models), maybeNull(query, bytes),
        pickLen(bytes, need, sizeof(query) / sizeof(double)),
        maybeNull(&var_E, bytes), maybeNull(var_G, bytes),
        pickLen(bytes, need, sizeof(var_G) / sizeof(double)), n_coords);
}

void fuzzPredictFullChecked(ByteStream& bytes, const StaticModels& models)
{
    double query[2 * kCoords], E_out = 0.0, G_out[2 * kCoords];
    double var_E = 0.0, var_G[2 * kCoords];
    fillArray(query, bytes);
    fillArray(G_out, bytes);
    fillArray(var_G, bytes);
    const int n_coords = pickExtent(bytes, kCoords);
    const long long need = n_coords > 0 ? n_coords : -1;

    (void)gpr_model_predict_full_checked(
        pickPredictionModel(bytes, models), maybeNull(query, bytes),
        pickLen(bytes, need, sizeof(query) / sizeof(double)),
        maybeNull(&E_out, bytes), maybeNull(G_out, bytes),
        pickLen(bytes, need, sizeof(G_out) / sizeof(double)),
        maybeNull(&var_E, bytes), maybeNull(var_G, bytes),
        pickLen(bytes, need, sizeof(var_G) / sizeof(double)), n_coords);
}

void fuzzPredictBatchChecked(ByteStream& bytes, const StaticModels& models)
{
    double queries[4 * kCoords], E_out[4], G_out[4 * kCoords];
    double var_E[4], var_G[4 * kCoords];
    fillArray(queries, bytes);
    fillArray(E_out, bytes);
    fillArray(G_out, bytes);
    fillArray(var_E, bytes);
    fillArray(var_G, bytes);

    const int n_queries = pickExtent(bytes, kQueries);
    const int n_coords = pickExtent(bytes, kCoords);
    const long long grid = checkedNeed(n_queries, n_coords);
    const long long rows = n_queries > 0 ? n_queries : -1;

    (void)gpr_model_predict_batch_checked(
        pickPredictionModel(bytes, models), maybeNull(queries, bytes),
        pickLen(bytes, grid, sizeof(queries) / sizeof(double)),
        maybeNull(E_out, bytes),
        pickLen(bytes, rows, sizeof(E_out) / sizeof(double)),
        maybeNull(G_out, bytes),
        pickLen(bytes, grid, sizeof(G_out) / sizeof(double)),
        maybeNull(var_E, bytes),
        pickLen(bytes, rows, sizeof(var_E) / sizeof(double)),
        maybeNull(var_G, bytes),
        pickLen(bytes, grid, sizeof(var_G) / sizeof(double)), n_queries,
        n_coords);
}

void fuzzHessianActionChecked(ByteStream& bytes, const StaticModels& models)
{
    double query[2 * kCoords], v[2 * kCoords], Hv[2 * kCoords];
    fillArray(query, bytes);
    fillArray(v, bytes);
    fillArray(Hv, bytes);
    const int n_coords = pickExtent(bytes, kCoords);
    const long long need = n_coords > 0 ? n_coords : -1;

    (void)gpr_model_predict_hessian_action_checked(
        pickPredictionModel(bytes, models), maybeNull(query, bytes),
        pickLen(bytes, need, sizeof(query) / sizeof(double)),
        maybeNull(v, bytes), pickLen(bytes, need, sizeof(v) / sizeof(double)),
        maybeNull(Hv, bytes), pickLen(bytes, need, sizeof(Hv) / sizeof(double)),
        n_coords);
}

void fuzzPredictionSupportedChecked(ByteStream& bytes,
                                    const StaticModels& models)
{
    double query[2 * kCoords];
    fillArray(query, bytes);
    int supported = 0;
    const int n_coords = pickExtent(bytes, kCoords);
    const long long need = n_coords > 0 ? n_coords : -1;
    (void)gpr_model_prediction_supported_checked(
        pickPredictionModel(bytes, models), maybeNull(query, bytes),
        pickLen(bytes, need, sizeof(query) / sizeof(double)), n_coords,
        maybeNull(&supported, bytes));
}

}  // namespace

#ifndef GPR_FUZZ_CAPI_TARGET
#error "GPR_FUZZ_CAPI_TARGET is required"
#endif

extern "C" int LLVMFuzzerInitialize(int* /*argc*/, char*** /*argv*/)
{
    (void)fixtureModels();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size)
{
    const StaticModels& models = fixtureModels();
    if (!models.ready()) failInit("fixtureModels not ready");

    ByteStream bytes(data, size);
    switch (GPR_FUZZ_CAPI_TARGET) {
        case 0:
            fuzzTrainChecked(bytes, models);
            break;
        case 1:
            fuzzUpdateChecked(bytes, models);
            break;
        case 2:
            fuzzPredictChecked(bytes, models);
            break;
        case 3:
            fuzzPredictVarianceChecked(bytes, models);
            break;
        case 4:
            fuzzPredictFullChecked(bytes, models);
            break;
        case 5:
            fuzzPredictBatchChecked(bytes, models);
            break;
        case 6:
            fuzzHessianActionChecked(bytes, models);
            break;
        case 7:
            fuzzPredictionSupportedChecked(bytes, models);
            break;
        default:
            break;
    }
    return 0;
}
