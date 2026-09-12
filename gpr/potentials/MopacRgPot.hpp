#pragma once

#ifdef GPRN_HAS_MOPAC

#include "rgpot/Potential.hpp"

#include <string>

namespace gpr {
namespace pot {

/** rgpot frontend that dlopens libmopacc.so (OpenMOPAC AM1). */
class MopacRgPot : public rgpot::Potential<MopacRgPot> {
public:
    struct Config {
        int charge = 0;
        int spin = 0;   // OpenMOPAC excitations, not multiplicity
        int model = 4;  // AM1
        double tolerance = 1.0;
        int max_time = 3600;
        std::string engine_path;
    };

    MopacRgPot();
    explicit MopacRgPot(const Config& cfg);
    ~MopacRgPot() override;

    MopacRgPot(const MopacRgPot&) = delete;
    MopacRgPot& operator=(const MopacRgPot&) = delete;

    void forceImpl(const rgpot::ForceInput& in,
                   rgpot::ForceOut* out) const override;

    [[nodiscard]] rgpot::PotCaps caps() const noexcept override {
        return {.reentrancy = rgpot::Reentrancy::ProcessSerial,
                .periodic = false};
    }

    [[nodiscard]] bool available() const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace pot
}  // namespace gpr

#endif
