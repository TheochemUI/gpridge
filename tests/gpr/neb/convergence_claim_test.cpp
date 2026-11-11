// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

#include "../../../gpr/neb/ConvergenceClaim.h"
#include "../../../gpr/neb/GPNEB.h"

namespace {

int g_fails = 0;

void expect(bool ok, const char* name)
{
    if (ok) {
        std::cout << "PASS " << name << "\n";
    } else {
        std::cout << "FAIL " << name << "\n";
        ++g_fails;
    }
}

gpr::neb::ConvergenceClaimInput ethaneBand()
{
    gpr::neb::ConvergenceClaimInput in;
    // String ethane, as recorded: the band maximum stays above the bar.
    // The first outer exits on drift at 12.6827. A later outer is
    // labelled converged at 0.676508. The saddle certificate force is
    // under the bar; the band maximum is not.
    in.band_max_force = 0.408379;
    in.ci_true_force = 0.03927317174191497;
    in.ci_force_measured = true;
    in.climbing_image_only = true;
    in.force_bar = 0.0514221;
    in.stop_name = "force";
    in.saddle_oracled = true;
    return in;
}

}  // namespace

int main()
{
    using gpr::neb::claimSearchConvergence;

    {
        const auto claim = claimSearchConvergence(ethaneBand());
        expect(claim.converged, "ethane climbing-image state is converged");
        const bool bare = claim.message == "Converged: yes" ||
                          claim.message == "Converged: yes (model-noise floor)";
        expect(!bare, "ethane band is not a bare Converged: yes");
        expect(claim.message.find("climbing-image") != std::string::npos,
               "ethane names the climbing-image criterion");
        expect(claim.message.find("above") != std::string::npos,
               "ethane says the band max is above the bar");
        std::cout << "ethane message: " << claim.message << "\n";
    }
    {
        auto in = ethaneBand();
        in.stop_name = "drift";
        in.band_max_force = 12.6827;
        in.ci_true_force = 12.6827;
        in.ci_force_measured = true;
        const auto claim = claimSearchConvergence(in);
        expect(!claim.converged, "drift exit is not converged");
        expect(claim.message == "Converged: no (drift)",
               "drift exit names drift");
        std::cout << "drift message: " << claim.message << "\n";
    }
    {
        auto in = ethaneBand();
        in.climbing_image_only = false;
        in.ci_force_measured = false;
        in.band_max_force = 0.676508;
        in.stop_name = "force";
        const auto claim = claimSearchConvergence(in);
        expect(!claim.converged, "band force 0.676508 is not under the bar");
        expect(claim.message.find("Converged: yes") == std::string::npos,
               "0.676508 does not print yes");
        std::cout << "slack-band message: " << claim.message << "\n";
    }
    {
        auto in = ethaneBand();
        in.climbing_image_only = false;
        in.band_max_force = 0.04;
        in.ci_true_force = 0.04;
        in.ci_force_measured = true;
        in.stop_name = "force";
        const auto claim = claimSearchConvergence(in);
        expect(claim.converged, "whole band under the bar converges");
        expect(claim.message == "Converged: yes",
               "whole band under the bar prints yes");
    }
    {
        auto in = ethaneBand();
        in.ci_true_force = 0.02;
        in.band_max_force = 0.02;
        in.stop_name = "model_noise";
        const auto claim = claimSearchConvergence(in);
        expect(claim.converged, "model-noise stop under the bar converges");
        expect(claim.message.find("model-noise") != std::string::npos,
               "model-noise stop names the floor");
        expect(claim.message.find("above") == std::string::npos,
               "a quiet band is not described as above the bar");
    }
    {
        // Historical hcch seed 1: kernel drift with the true CI force
        // still above the bar must not wear a converged label.
        auto in = ethaneBand();
        in.stop_name = "drift";
        in.ci_true_force = 0.0536385;
        in.band_max_force = 0.0536385;
        in.force_bar = 0.0514221;
        const auto claim = claimSearchConvergence(in);
        expect(!claim.converged, "hcch drift above the bar is not converged");
        expect(claim.message.find("yes") == std::string::npos,
               "hcch drift does not print yes");
    }

    {
        Eigen::VectorXd start(6);
        Eigen::VectorXd finish(6);
        start << 0, 0, 0, 0, 0, 4;
        finish << 0, 0, 0, 0, 0, 5;
        gpr::neb::NEBPath path(start, finish, 1);
        gpr::neb::GPNEBResult drift;
        drift.converged = true;
        gpr::neb::recordSearchReport(drift, path, "drift");
        expect(drift.stop_reason == "drift",
               "a drift exit keeps its name when the flag is set");
        gpr::neb::GPNEBResult force;
        force.converged = true;
        gpr::neb::recordSearchReport(force, path, "force");
        expect(force.stop_reason == "force",
               "a force exit still names force when the flag is set");
    }

    // Band-max scan, the same reduction recordSearchReport does once
    // per search. Inputs change every call. The sink is volatile so
    // the compiler cannot drop the loop.
    volatile double band_sink = 0.0;
    for (int images : {8, 18, 36}) {
        const int reps = 20000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < reps; ++rep) {
            double band_max = 0.0;
            bool saw = false;
            for (int image = 1; image < images - 1; ++image) {
                const double force =
                    0.01 * static_cast<double>((rep * 17 + image * 3) % 97);
                if (!std::isfinite(force)) continue;
                band_max = saw ? std::max(band_max, force) : force;
                saw = true;
            }
            band_sink = band_sink + (saw ? band_max : 0.0);
        }
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
        std::cout << "band_scan images=" << images << " reps=" << reps
                  << " wall_s=" << seconds
                  << " ns_per_scan=" << (seconds * 1e9 / reps) << "\n";
    }
    if (band_sink < 0.0) std::cout << "unreachable\n";
    std::cout << "failures=" << g_fails << "\n";
    return g_fails == 0 ? 0 : 1;
}
