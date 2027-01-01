// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "UnifiedConfigMessage.h"

#include "CapnProtoManager.h"

#ifdef USE_CAPNP
#include <capnp/serialize.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ForceNormCodec.h"
#include "TomlConfigLoader.h"
#include "gpr/ParameterDefaults.h"

namespace gpr::io {
namespace {

void initializeDimerDefaults(gpr::schema::InputParameters::Builder params)
{
    gpr::InputParameters defaults;
    gpr::applyGprdDimerDefaults(defaults);
    bool explicit_gp_sigma2 = false;
    bool explicit_jitter = false;
    bool explicit_sigma2 = false;
    bool explicit_max_iter = false;
    bool explicit_tol_func = false;
    bool explicit_tol_sol = false;
    for (const auto field: params.asReader().getGpInitializationFields()) {
        using Field = gpr::schema::GpInitializationField;
        switch (field) {
            case Field::COVARIANCE_NOISE:
                explicit_gp_sigma2 = true;
                break;
            case Field::JITTER:
                explicit_jitter = true;
                break;
            case Field::LIKELIHOOD_NOISE:
                explicit_sigma2 = true;
                break;
            case Field::MAX_ITERATIONS:
                explicit_max_iter = true;
                break;
            case Field::FUNCTION_TOLERANCE:
                explicit_tol_func = true;
                break;
            case Field::SOLUTION_TOLERANCE:
                explicit_tol_sol = true;
                break;
            default:
                break;
        }
    }
    auto gp = params.getGpr();
    if (!explicit_gp_sigma2) gp.setGpSigma2(defaults.gp_sigma2.value);
    if (!explicit_jitter) gp.setJitterSigma2(defaults.jitter_sigma2.value);
    if (!explicit_sigma2) gp.setNoiseSigma2(defaults.sigma2.value);
    auto prior = gp.getPrior();
    prior.setMu(defaults.prior_mu.value);
    prior.setNu(defaults.prior_nu.value);
    prior.setS2(defaults.prior_s2.value);
    auto optimizer = params.getOptimizer();
    if (!explicit_max_iter) optimizer.setMaxIter(defaults.max_iter.value);
    if (!explicit_tol_func) optimizer.setTolFunc(defaults.tolerance_func.value);
    if (!explicit_tol_sol) optimizer.setTolSol(defaults.tolerance_sol.value);
    optimizer.setCheckDerivative(defaults.check_derivative.value == "true");
    auto scg = optimizer.initScg();
    scg.setLambdaLimit(defaults.lambda_limit.value);
    scg.setLambda(defaults.lambda.value);
    scg.setCurvatureMode(
        defaults.curvature_mode.value == "finite_difference"
            ? gpr::schema::ScgCurvatureMode::FINITE_DIFFERENCE
        : defaults.curvature_mode.value == "nlml_hessian_vector"
            ? gpr::schema::ScgCurvatureMode::NLML_HESSIAN_VECTOR
            : gpr::schema::ScgCurvatureMode::EXACT);
    auto early = params.getEarlyStopping();
    early.setDistMetric(gpr::schema::DistanceMetric::EMD);
    early.setThreshold(defaults.es_threshold.value);
    early.setUseAdaptiveThreshold(defaults.es_use_adaptive_threshold.value);
    early.setAdaptiveA(defaults.es_adaptive_A.value);
    early.setAdaptiveFloor(defaults.es_adaptive_floor.value);
    early.setTMin(defaults.es_t_min.value);
    early.setDeltaExplore(defaults.es_delta_explore.value);
    early.setHalfLife(defaults.es_half_life.value);
    auto debug = params.getDebug();
    debug.setReportLevel(defaults.report_level.value);
    debug.setDebugLevel(defaults.debug_level.value);
    debug.setDebugOutDir(defaults.debug_output_dir.value.c_str());
    debug.setDebugPosFile(defaults.debug_output_file_R.value.c_str());
    debug.setDebugEnergyFile(defaults.debug_output_file_E.value.c_str());
    debug.setDebugGradFile(defaults.debug_output_file_G.value.c_str());
    debug.setDebugOutExt(defaults.debug_output_file_extension.value.c_str());
    auto dimer = params.getMethod().initDimer();
    dimer.setActdistFro(defaults.actdist_fro.value);
    dimer.setDimerSep(defaults.dimer_sep.value);
    dimer.setMethodRot(gpr::schema::DimerOptimizer::LBFGS);
    dimer.setMethodTrans(gpr::schema::DimerOptimizer::LBFGS);
    auto translation = dimer.initParamTrans();
    translation.setStepLength(defaults.param_trans.value[0]);
    translation.setMaxStepLength(defaults.param_trans.value[1]);
    translation.setRotremThresh(
        defaults.rotation_removal_projection_threshold.value);
    dimer.setFinalConvergenceForce(defaults.T_dimer.value);
    auto initial = dimer.initInitialRotations();
    initial.setMaxIterations(defaults.num_iter_initrot.value);
    initial.setUseGpr(defaults.initrot_nogp.value == 0);
    initial.setConvergenceAngle(defaults.T_anglerot_init.value);
    auto relaxation = dimer.initRelaxation();
    relaxation.setMaxOuterIterations(defaults.num_bigiter.value);
    relaxation.setMaxInnerIterations(defaults.num_iter.value);
    relaxation.setMaxRotationIterations(defaults.num_iter_rot_gp.value);
    relaxation.initConvergence().setAngle(defaults.T_anglerot_gp.value);
    relaxation.setAssumeManyIterations(defaults.islarge_num_iter.value != 0);
    relaxation.setWarmupFromInitialLocation(defaults.num_bigiter_initloc.value);
    relaxation.setWarmupFromInitHyperparameters(
        defaults.num_bigiter_initparam.value);
    dimer.setDivisorTdimerGP(defaults.divisor_T_dimer_gp.value);
    dimer.setMidpointMaxDisp(defaults.disp_max.value);
    dimer.setRatioAtLimit(defaults.ratio_at_limit.value);
    dimer.setConvergenceForceNorm(
        encodeForceNorm(static_cast<ConvergenceNormType>(
            defaults.convergence_force_norm.value)));
    dimer.setUseSellaInternal(defaults.use_sella_internal.value);
}

}  // namespace

bool isTomlConfigPath(const std::string& path)
{
    constexpr std::string_view extension = ".toml";
    if (path.size() < extension.size()) return false;
    std::string tail = path.substr(path.size() - extension.size());
    std::transform(tail.begin(), tail.end(), tail.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return tail == extension;
}

struct UnifiedConfigMessage::BinaryStorage {
    int fd = -1;
    void* mapped = nullptr;
    std::size_t size = 0;
    std::unique_ptr<capnp::FlatArrayMessageReader> message;

    ~BinaryStorage()
    {
        message.reset();
        if (mapped != nullptr) munmap(mapped, size);
        if (fd >= 0) close(fd);
    }
};

UnifiedConfigMessage::UnifiedConfigMessage(const std::string& path,
                                           UnifiedConfigMethod method)
{
    const bool legacy_only = method == UnifiedConfigMethod::LegacyDimerBinary;
    if (!legacy_only && isTomlConfigPath(path)) {
        toml_message_ = std::make_unique<capnp::MallocMessageBuilder>();
        loadInputParametersFromToml(path, *toml_message_);
        if (method == UnifiedConfigMethod::Dimer) {
            auto root = toml_message_->getRoot<gpr::schema::InputParameters>();
            const auto stencil =
                root.getMethod().getNeb().getVibrationalStencil();
            initializeDimerDefaults(root);
            root.getMethod().getDimer().setVibrationalStencil(stencil);
        }
        return;
    }

    // The member owns each resource as it is acquired, including when
    // parsing throws before this object's constructor returns.
    binary_ = std::make_unique<BinaryStorage>();
    auto& storage = *binary_;
    // A pipe can block in open before fstat has a chance to reject it.
    storage.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (storage.fd < 0) {
        throw std::runtime_error("Could not open configuration: " + path);
    }
    struct stat file_stats;
    if (fstat(storage.fd, &file_stats) < 0) {
        throw std::runtime_error("Could not stat configuration: " + path);
    }
    if (!S_ISREG(file_stats.st_mode)) {
        throw std::runtime_error("Configuration is not a regular file: " +
                                 path);
    }
    if (file_stats.st_size <= 0 ||
        static_cast<std::uintmax_t>(file_stats.st_size) >
            std::numeric_limits<std::size_t>::max() ||
        file_stats.st_size % sizeof(capnp::word) != 0) {
        throw std::runtime_error(
            "Configuration must contain complete Cap'n Proto words: " + path);
    }
    storage.size = static_cast<std::size_t>(file_stats.st_size);
    void* mapped =
        mmap(nullptr, storage.size, PROT_READ, MAP_PRIVATE, storage.fd, 0);
    if (mapped == MAP_FAILED) {
        throw std::runtime_error("Could not map configuration: " + path);
    }
    storage.mapped = mapped;
    const auto words = kj::ArrayPtr<const capnp::word>(
        static_cast<const capnp::word*>(storage.mapped),
        storage.size / sizeof(capnp::word));
    storage.message = std::make_unique<capnp::FlatArrayMessageReader>(words);
    if (readerIsLegacyDimer(*storage.message)) {
        toml_message_ = std::make_unique<capnp::MallocMessageBuilder>();
        auto root = toml_message_->initRoot<gpr::schema::InputParameters>();
        initializeDimerDefaults(root);
        overlayLegacyDimerReader(*storage.message, root);
        root.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
        binary_.reset();
        return;
    }
    if (legacy_only) {
        throw std::runtime_error("Expected a gprd_params binary: " + path);
    }
    const auto version =
        storage.message->getRoot<gpr::schema::InputParameters>()
            .getSchemaVersion();
    if (version > gpr::schema::CURRENT_SCHEMA_VERSION) {
        throw std::runtime_error(
            "Configuration " + path + " uses schema version " +
            std::to_string(version) + "; this build reads up to " +
            std::to_string(gpr::schema::CURRENT_SCHEMA_VERSION));
    }
}

UnifiedConfigMessage::~UnifiedConfigMessage() = default;

OracleSelection readOracleSelection(gpr::schema::InputParameters::Reader params)
{
    OracleSelection out;
    if (params.hasPotential()) out.potential = params.getPotential().cStr();
    if (params.hasPotentialConfig()) {
        capnp::MallocMessageBuilder message;
        message.setRoot(params.getPotentialConfig());
        const auto words = capnp::messageToFlatArray(message);
        const auto bytes = words.asBytes();
        out.potential_config.assign(bytes.begin(), bytes.end());
    }
    if (params.hasOraclePlugin()) {
        const auto plugin = params.getOraclePlugin();
        out.plugin_name = plugin.getPluginName().cStr();
        out.library_path = plugin.getLibraryPath().cStr();
        out.params_path = plugin.getParamsPath().cStr();
        const auto payload = plugin.getOpaquePayload();
        out.opaque_payload.assign(payload.begin(), payload.end());
    }
    return out;
}

gpr::schema::InputParameters::Reader UnifiedConfigMessage::reader() const
{
    if (toml_message_) {
        return toml_message_->getRoot<gpr::schema::InputParameters>()
            .asReader();
    }
    return binary_->message->getRoot<gpr::schema::InputParameters>();
}

}  // namespace gpr::io
#endif
