// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <istream>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../gpr/ml/GaussianProcessRegression.h"

namespace gpr::io {

/// Exact descriptor identity; moving positions belong to the observations.
inline std::string seedKernelIdentity(const GaussianProcessRegression& gp,
                                      const AtomsConfiguration& atoms)
{
    std::ostringstream out;
    out << std::setprecision(17) << "v1 "
        << static_cast<int>(gp.getModelProfile()) << ' '
        << gp.getUseZBLPriorMean() << ' ' << gp.getUseFFPriorMean() << ' '
        << gp.getSexpAtCovarianceFunction().usesManifoldChart();
    const auto matrix = [&](const auto& value) {
        out << ' ' << value.rows() << ' ' << value.cols();
        for (Eigen::Index i = 0; i < value.rows(); ++i)
            for (Eigen::Index j = 0; j < value.cols(); ++j)
                out << ' ' << +value(i, j);
    };
    matrix(atoms.atomicNrs);
    matrix(atoms.is_frozen);
    matrix(atoms.type);
    matrix(atoms.atoms_mov.type);
    matrix(atoms.atoms_froz_active.type);
    matrix(atoms.atoms_froz_active.positions);
    matrix(atoms.pairtype);
    for (const double entry: atoms.cell)
        out << ' ' << entry;
    return out.str();
}

inline void writeSeedKernel(std::ostream& out,
                            const GaussianProcessRegression& gp,
                            const AtomsConfiguration& atoms)
{
    const auto& covariance = gp.getSexpAtCovarianceFunction();
    const auto& lengths = covariance.getLengthScaleRef();
    out << std::setprecision(17) << "magnSigma2 " << covariance.getMagnSigma2()
        << '\n'
        << "constSigma2 " << gp.getConstantCovarianceFunction().getConstSigma2()
        << '\n'
        << "sigma2 " << gp.getLikGaussian().getSigma2() << '\n'
        << "lengthScale " << lengths.size();
    for (Eigen::Index i = 0; i < lengths.size(); ++i)
        out << ' ' << lengths.data()[i];
    out << "\noutputTransform " << gp.outputMean() << ' ' << gp.outputScale()
        << ' ' << gp.outputMeanFrozen() << "\nidentity "
        << seedKernelIdentity(gp, atoms) << '\n';
    if (!out) throw std::runtime_error("could not write seed kernel");
}

/// Validate the complete seed before changing any model parameter.
inline bool readSeedKernel(std::istream& input, GaussianProcessRegression& gp,
                           const AtomsConfiguration& atoms,
                           bool require_identity,
                           bool preserve_source_noise = false)
{
    double magnitude = -1.0, constant = -1.0;
    double source_noise = -1.0;
    double mean = gp.outputMean(), scale = gp.outputScale();
    int frozen_mean = gp.outputMeanFrozen();
    std::vector<double> lengths;
    std::set<std::string> seen;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::string key;
        if (!(row >> key)) continue;
        if (!seen.insert(key).second) return false;
        if (key == "identity") {
            std::string identity;
            std::getline(row >> std::ws, identity);
            if (identity != seedKernelIdentity(gp, atoms)) return false;
            continue;
        }
        if (key == "magnSigma2") {
            row >> magnitude;
        } else if (key == "constSigma2") {
            row >> constant;
        } else if (key == "lengthScale") {
            std::size_t count = 0;
            row >> count;
            if (!row || count == 0 || count != atoms.n_pt) return false;
            lengths.resize(count);
            for (auto& length: lengths)
                row >> length;
        } else if (key == "outputTransform") {
            row >> mean >> scale >> frozen_mean;
        } else if (key == "sigma2") {
            row >> source_noise;
            if (!std::isfinite(source_noise) || source_noise < 0.0)
                return false;
        } else {
            return false;
        }
        if (!row) return false;
        std::string extra;
        if (row >> extra) return false;
    }
    if (input.bad() || (require_identity && !seen.count("identity")) ||
        (seen.count("identity") && !seen.count("outputTransform")) ||
        lengths.size() !=
            static_cast<std::size_t>(
                gp.getSexpAtCovarianceFunction().getLengthScaleRef().size()) ||
        lengths.empty() || !std::isfinite(magnitude) || magnitude <= 0.0 ||
        !std::isfinite(constant) || constant < 0.0 || !std::isfinite(mean) ||
        !std::isfinite(scale) || scale <= 0.0 ||
        (frozen_mean != 0 && frozen_mean != 1))
        return false;
    for (const double length: lengths)
        if (!std::isfinite(length) || length <= 0.0) return false;

    // An archive handoff preserves its physical likelihood variance. An
    // independent fit keeps the destination's configured resolution.
    const double scale_squared = scale * scale;
    if (preserve_source_noise &&
        (!seen.count("sigma2") || !seen.count("outputTransform") ||
         !(source_noise > 0.0) || !std::isfinite(scale_squared) ||
         !(scale_squared > 0.0)))
        return false;
    const double physical_noise = preserve_source_noise
                                      ? source_noise * scale_squared
                                      : gp.getLikGaussian().getSigma2() *
                                            gp.outputScale() * gp.outputScale();
    const double training_noise = physical_noise / scale / scale;
    if (!std::isfinite(physical_noise) || !std::isfinite(training_noise) ||
        training_noise < 0.0 ||
        (preserve_source_noise && !(training_noise > 0.0)))
        return false;
    gp.restoreOutputTransform(mean, scale, frozen_mean != 0);
    if (preserve_source_noise)
        (void)gp.setLikelihoodNoiseVariance(physical_noise);
    else
        gp.getLikGaussian().setSigma2(training_noise);
    auto& covariance = gp.getSexpAtCovarianceFunction();
    covariance.setMagnSigma2(magnitude);
    gp.getConstantCovarianceFunction().setConstSigma2(constant);
    std::copy(lengths.begin(), lengths.end(),
              covariance.getLengthScaleRef().data());
    return true;
}

}  // namespace gpr::io
