#ifdef GPRN_HAS_MOPAC

#include "gpr/potentials/MopacRgPot.hpp"

#include "rgpot/units.hpp"

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpr {
namespace pot {
namespace {

using units = rgpot::units;

struct MopacCParams {
    int charge;
    int spin;
    int model;
    double tolerance;
    int max_time;
};

struct MopacCResult {
    int ok;
    double energy_h;
    char message[512];
};

using EnergyGradientFn = MopacCResult (*)(int, const double*, const int*,
                                          const void*, size_t, double*);
using SetParamsFn = int (*)(const void*, size_t);
using AbiVersionFn = int (*)(void);
using AvailableFn = int (*)(void);

constexpr int kAbiVersion = 1;

std::vector<std::string> candidates(const std::string& explicit_path) {
    std::vector<std::string> out;
    if (!explicit_path.empty()) out.push_back(explicit_path);
    if (const char* e = std::getenv("MOPACC_LIBRARY")) out.emplace_back(e);
    if (const char* e = std::getenv("RGPOT_MOPACC_ENGINE")) out.emplace_back(e);
    out.emplace_back("libmopacc.so");
    out.emplace_back("./libmopacc.so");
    return out;
}

}  // namespace

struct MopacRgPot::Impl {
    void* handle = nullptr;
    EnergyGradientFn energy_gradient = nullptr;
    SetParamsFn set_params = nullptr;
    AbiVersionFn abi_version = nullptr;
    AvailableFn available = nullptr;
    MopacCParams params{};
    std::string load_error;
    mutable std::vector<double> grad;

    ~Impl() {
        if (handle) dlclose(handle);
    }

    bool load(const std::string& engine_path) {
        std::string last;
        for (const auto& cand : candidates(engine_path)) {
            handle = dlopen(cand.c_str(), RTLD_NOW | RTLD_GLOBAL);
            if (handle) break;
            const char* err = dlerror();
            last = err ? err : cand;
        }
        if (!handle) {
            load_error = "libmopacc not loaded: " + last;
            return false;
        }
        energy_gradient = reinterpret_cast<EnergyGradientFn>(
            dlsym(handle, "mopacc_energy_gradient"));
        set_params =
            reinterpret_cast<SetParamsFn>(dlsym(handle, "mopacc_set_params"));
        abi_version = reinterpret_cast<AbiVersionFn>(
            dlsym(handle, "mopacc_c_abi_version"));
        available =
            reinterpret_cast<AvailableFn>(dlsym(handle, "mopacc_available"));
        if (!energy_gradient) {
            load_error = "engine missing mopacc_energy_gradient";
            return false;
        }
        if (abi_version && abi_version() != kAbiVersion) {
            load_error = "incompatible mopacc ABI";
            return false;
        }
        if (available && !available()) {
            load_error = "mopacc stub (libmopac not linked)";
            return false;
        }
        return true;
    }
};

MopacRgPot::MopacRgPot() : MopacRgPot(Config{}) {}

MopacRgPot::MopacRgPot(const Config& cfg)
    : rgpot::Potential<MopacRgPot>(rgpot::PotType::UNKNOWN), impl_(new Impl) {
    impl_->params.charge = cfg.charge;
    impl_->params.spin = cfg.spin;
    impl_->params.model = cfg.model;
    impl_->params.tolerance = cfg.tolerance;
    impl_->params.max_time = cfg.max_time;
    if (!impl_->load(cfg.engine_path)) {
        throw std::runtime_error(impl_->load_error);
    }
    if (impl_->set_params) {
        (void)impl_->set_params(&impl_->params, sizeof(impl_->params));
    }
}

MopacRgPot::~MopacRgPot() { delete impl_; }

bool MopacRgPot::available() const {
    return impl_ && impl_->energy_gradient &&
           (!impl_->available || impl_->available());
}

void MopacRgPot::forceImpl(const rgpot::ForceInput& in,
                           rgpot::ForceOut* out) const {
    if (!available()) {
        throw std::runtime_error(std::string("MOPAC engine not loaded: ") +
                                 (impl_ ? impl_->load_error : "no impl"));
    }
    const int n = static_cast<int>(in.nAtoms);
    if (n <= 0) throw std::runtime_error("MopacRgPot: nAtoms must be positive");
    if (!in.pos || !in.atmnrs || !out || !out->F) {
        throw std::runtime_error("MopacRgPot: null buffer");
    }
    impl_->grad.assign(static_cast<size_t>(n) * 3u, 0.0);
    MopacCResult res = impl_->energy_gradient(
        n, in.pos, in.atmnrs, &impl_->params, sizeof(impl_->params),
        impl_->grad.data());
    if (!res.ok) {
        throw std::runtime_error(std::string("MOPAC AM1 failed: ") +
                                 res.message);
    }
    out->energy = res.energy_h * units::HARTREE_TO_EV;
    out->variance = 0.0;
    for (int i = 0; i < n * 3; ++i) {
        out->F[static_cast<size_t>(i)] =
            impl_->grad[static_cast<size_t>(i)] * units::NEG_GRAD_TO_FORCE;
    }
}

}  // namespace pot
}  // namespace gpr

#endif
