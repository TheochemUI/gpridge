// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "TrainingProduct.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "LinalgThreads.h"
#include "TrainingProductApi.h"
#include "schemeii/SchemeII.h"

namespace gpr::linalg {
namespace {
struct ProductLibrary {
    void* library = nullptr;
    void* workspace = nullptr;
    decltype(&gpr_training_product_destroy_v1) destroy = nullptr;
    decltype(&gpr_training_product_gemm_v1) gemm = nullptr;
    std::mutex execution;

    ~ProductLibrary()
    {
        if (workspace) destroy(workspace);
        if (library) dlclose(library);
    }
};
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
}  // namespace gpr::linalg
