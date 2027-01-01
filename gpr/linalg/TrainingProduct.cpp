// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "TrainingProduct.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <rgsafemath_gram.hpp>
#include <stdexcept>

#if defined(GPR_LINALG_SCALAPACK)
#include "DistributedState.h"
#endif
#include "LinalgThreads.h"
#include "MemoryBudget.h"
#include "TileParallel.h"
#include "TrainingProductApi.h"
#include "schemeii/SchemeII.h"

namespace gpr::linalg {
namespace {
struct ProductLibrary {
    void* library = nullptr;
    void* workspace = nullptr;
    decltype(&gpr_training_product_destroy_v1) destroy = nullptr;
    decltype(&gpr_training_product_gemm_v1) gemm = nullptr;
    decltype(&rgsafemath_gram_filter_v1) gram_filter = nullptr;
    std::mutex execution;

    ~ProductLibrary()
    {
        if (workspace) destroy(workspace);
        if (library) dlclose(library);
    }
};

bool spansOverlap(const double* a_begin, std::size_t a_len,
                  const double* b_begin, std::size_t b_len) noexcept
{
    if (a_len == 0 || b_len == 0) return false;
    const double* a_end = a_begin + a_len;
    const double* b_end = b_begin + b_len;
    std::less<const double*> less;
    return less(a_begin, b_end) && less(b_begin, a_end);
}

std::size_t columnMajorSpanLength(Eigen::Index rows, Eigen::Index cols,
                                  Eigen::Index stride) noexcept
{
    if (rows <= 0 || cols <= 0) return 0;
    return static_cast<std::size_t>(cols - 1) *
               static_cast<std::size_t>(stride) +
           static_cast<std::size_t>(rows);
}

template <class Matrix>
void completeColumns(const Matrix& x, ProductMatrix out, bool filtered)
{
    // Column j also owns its reflection. No other task reads or writes it.
    auto complete = [&](long j) {
        rgsafemath::exact_gram_column(x.rows(), x.cols(), x.data(),
                                      x.rowStride(), x.colStride(), out.data(),
                                      out.outerStride(), j, filtered);
    };
    // Form the triangular work estimate without overflowing n * n * k.
    constexpr Eigen::Index serial_products = 4096;
    if (x.size() <= 2 * serial_products / (x.rows() + 1)) {
        for (Eigen::Index j = 0; j < x.rows(); ++j)
            complete(j);
    } else {
        parallelFor(x.rows(), complete);
    }
}

bool canPackRows(Eigen::Index entries)
{
    // Avoid filesystem probes for small workspaces. For larger copies
    // reserve half of each rank's remaining headroom for the fit.
    constexpr auto local_bytes = 8 * 1024 * 1024;
    if (entries <= static_cast<Eigen::Index>(local_bytes / sizeof(double)))
        return true;
    int ranks = 1;
#if defined(GPR_LINALG_SCALAPACK)
    ranks = DistributedState::instance().node_ranks();
#endif
    auto budget = availableHostBudget();
    if (budget) *budget /= 2;
    return fitsRankShare(entries * sizeof(double), budget, ranks);
}

void completeGramExact(ConstProductMatrix x, ProductMatrix out, bool only_nan)
{
    // A filtered product can have just one missing pair. Complete it in
    // place. A full product reuses every row n times, so pack those rows
    // once for the contiguous certified dot product.
    if (only_nan || x.rows() == 1 || x.cols() == 1 || !canPackRows(x.size())) {
        completeColumns(x, out, only_nan);
        return;
    }
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> rows;
    try {
        rows.resize(x.rows(), x.cols());
    } catch (const std::bad_alloc&) {
        completeColumns(x, out, false);
        return;
    }
    // Waking a second team for a short copy can cost more than the dots.
    constexpr Eigen::Index serial_entries = 16384;
    if (x.size() <= serial_entries) {
        rows = x;
    } else {
        parallelFor(x.rows(), [&](long i) { rows.row(i) = x.row(i); });
    }
    completeColumns(rows, out, false);
}

std::mutex configuration;
std::shared_ptr<ProductLibrary> configured;
std::shared_ptr<const schemeii::Context> configured_scheme;

std::shared_ptr<ProductLibrary> current()
{
    std::lock_guard lock(configuration);
    return configured;
}

int linalgThreadSource()
{
    return configuredLinalgThreads();
}
}  // namespace

std::shared_ptr<const schemeii::Context> schemeIIContext()
{
    std::lock_guard lock(configuration);
    return configured_scheme;
}

void configureTrainingProductLibrary(const std::string& library)
{
    std::shared_ptr<ProductLibrary> replacement;
    std::shared_ptr<schemeii::Context> scheme;
    if (schemeii::isSpec(library)) {
        // In-process Scheme II engine; no device library is loaded.
        scheme = std::make_shared<schemeii::Context>(
            schemeii::parseOptions(library));
        scheme->setThreadSource(&linalgThreadSource);
        std::fprintf(stderr, "[training-product] scheme2 %s\n",
                     scheme->describe(256).c_str());
    } else if (!library.empty()) {
        replacement = std::make_shared<ProductLibrary>();
        auto& state = *replacement;
        state.library = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!state.library) throw std::runtime_error(dlerror());
        const auto create =
            reinterpret_cast<decltype(&gpr_training_product_create_v1)>(
                dlsym(state.library, "gpr_training_product_create_v1"));
        state.destroy =
            reinterpret_cast<decltype(&gpr_training_product_destroy_v1)>(
                dlsym(state.library, "gpr_training_product_destroy_v1"));
        state.gemm = reinterpret_cast<decltype(&gpr_training_product_gemm_v1)>(
            dlsym(state.library, "gpr_training_product_gemm_v1"));
        if (!create || !state.destroy || !state.gemm)
            throw std::runtime_error("incompatible training product library");
        state.gram_filter =
            reinterpret_cast<decltype(&rgsafemath_gram_filter_v1)>(
                dlsym(state.library, "rgsafemath_gram_filter_v1"));
        char error[1024]{};
        state.workspace = create(error, sizeof(error));
        if (!state.workspace) throw std::runtime_error(error);
    }
    std::lock_guard lock(configuration);
    configured = std::move(replacement);
    configured_scheme = std::move(scheme);
}

bool trainingProductConfigured()
{
    std::lock_guard lock(configuration);
    return configured != nullptr || configured_scheme != nullptr;
}

bool trainingProductLibraryLoaded()
{
    return current() != nullptr;
}

bool tryTrainingProduct(ConstProductMatrix a, ConstProductMatrix b,
                        ProductMatrix c, bool transpose_a, bool transpose_b,
                        double alpha, double beta, bool partitioned)
{
    const auto state = current();
    const auto scheme = schemeIIContext();
    if (!state && !scheme) return false;
    const Eigen::Index m = transpose_a ? a.cols() : a.rows();
    const Eigen::Index k = transpose_a ? a.rows() : a.cols();
    const Eigen::Index n = transpose_b ? b.rows() : b.cols();
    if (k != (transpose_b ? b.cols() : b.rows()) || c.rows() != m ||
        c.cols() != n)
        throw std::invalid_argument("invalid training product dimensions");
    // Small matrices do not amortize device transfer and modular GEMM launch
    // costs. This floor also keeps scalar and vector operations on the host.
    if (std::min({m, n, k}) == 0 || (!partitioned && std::min({m, n, k}) < 128))
        return false;
    if (scheme) {
        scheme->gemm(transpose_a, transpose_b, m, n, k, alpha, a.data(),
                     a.outerStride(), b.data(), b.outerStride(), beta, c.data(),
                     c.outerStride());
        return true;
    }
    std::lock_guard lock(state->execution);
    char error[1024]{};
    if (state->gemm(state->workspace, transpose_a, transpose_b, m, n, k, alpha,
                    a.data(), a.outerStride(), b.data(), b.outerStride(), beta,
                    c.data(), c.outerStride(), error, sizeof(error)))
        throw std::runtime_error(error);
    return true;
}

Eigen::MatrixXd trainingProduct(ConstProductMatrix a, ConstProductMatrix b,
                                bool transpose_a, bool transpose_b)
{
    const Eigen::Index m = transpose_a ? a.cols() : a.rows();
    const Eigen::Index k = transpose_a ? a.rows() : a.cols();
    const Eigen::Index n = transpose_b ? b.rows() : b.cols();
    if (k != (transpose_b ? b.cols() : b.rows()))
        throw std::invalid_argument("invalid training product dimensions");
    Eigen::MatrixXd c(m, n);
    if (!tryTrainingProduct(a, b, c, transpose_a, transpose_b)) {
        if (transpose_a && transpose_b)
            c.noalias() = a.transpose() * b.transpose();
        else if (transpose_a)
            c.noalias() = a.transpose() * b;
        else if (transpose_b)
            c.noalias() = a * b.transpose();
        else
            c.noalias() = a * b;
    }
    return c;
}

bool trainingProductHasCertifiedGram()
{
    const auto state = current();
    return state != nullptr && state->gram_filter != nullptr;
}

bool tryCertifiedTrainingGram(ConstProductMatrix x, ProductMatrix out,
                              bool correction, std::uint64_t* undecided_out)
{
    const Eigen::Index n = x.rows();
    const Eigen::Index k = x.cols();
    if (out.rows() != n || out.cols() != n)
        throw std::invalid_argument("invalid certified Gram output dimensions");
    if (spansOverlap(x.data(), columnMajorSpanLength(n, k, x.outerStride()),
                     out.data(),
                     columnMajorSpanLength(n, n, out.outerStride())))
        throw std::invalid_argument(
            "certified Gram input and output must not overlap");
    const auto state = current();
    if (!state || !state->gram_filter) return false;
    if (n == 0) {
        if (undecided_out) *undecided_out = 0;
        return true;
    }
    if (k == 0) {
        out.setZero();
        if (undecided_out) *undecided_out = 0;
        return true;
    }
    if (k > RGSAFEMATH_GRAM_MAX_K) return false;

    std::uint64_t undecided = 0;
    {
        std::lock_guard lock(state->execution);
        char error[1024]{};
        const int rc = state->gram_filter(state->workspace, n, k, x.data(),
                                          x.outerStride(), correction ? 1 : 0,
                                          out.data(), out.outerStride(),
                                          &undecided, error, sizeof(error));
        if (rc != 0) {
            throw std::runtime_error(
                error[0] ? error : "rgsafemath_gram_filter_v1 failed");
        }
    }
    if (undecided != 0) {
        completeGramExact(x, out, /*only_nan=*/true);
    }
    if (undecided_out) *undecided_out = undecided;
    return true;
}

Eigen::MatrixXd certifiedTrainingGram(ConstProductMatrix x, bool correction,
                                      std::uint64_t* undecided_out)
{
    const Eigen::Index n = x.rows();
    Eigen::MatrixXd out(n, n);
    if (tryCertifiedTrainingGram(x, out, correction, undecided_out)) return out;
    if (n == 0 || x.cols() == 0) {
        out.setZero();
        if (undecided_out) *undecided_out = 0;
        return out;
    }
    completeGramExact(x, out, /*only_nan=*/false);
    if (undecided_out) {
        const auto un = static_cast<std::uint64_t>(n);
        *undecided_out = un * un;
    }
    return out;
}
}  // namespace gpr::linalg
