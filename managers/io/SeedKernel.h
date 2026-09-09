// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <istream>
#include <map>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../gpr/ml/GaussianProcessRegression.h"
#include "ReadConLoader.h"

namespace gpr::io {

/// Atomic descriptor identity; moving positions belong to the observations.
inline std::string seedKernelAtomsIdentity(const AtomsConfiguration& atoms)
{
    std::ostringstream out;
    out << std::setprecision(17);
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

inline std::string seedKernelIdentity(const GaussianProcessRegression& gp,
                                      const AtomsConfiguration& atoms)
{
    std::ostringstream out;
    out << "v1 " << static_cast<int>(gp.getModelProfile()) << ' '
        << gp.getUseZBLPriorMean() << ' ' << gp.getUseFFPriorMean() << ' '
        << gp.getSexpAtCovarianceFunction().usesManifoldChart()
        << seedKernelAtomsIdentity(atoms);
    return out.str();
}

/// Restore a saved type map before GP initialization. Physical composition,
/// frozen geometry, cell, and the rebuilt pair ordering must match exactly.
/// Kernel parameters and model-profile compatibility are checked separately
/// by readSeedKernel after the destination GP is initialized.
inline bool readSeedKernelAtomTypes(std::istream& input,
                                    AtomsConfiguration& atoms,
                                    const InputParameters& parameters)
{
    const Eigen::Index n = atoms.atomicNrs.size();
    if (n <= 0) return false;
    std::string line, identity;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::string key;
        if (row >> key && key == "identity") {
            if (!identity.empty()) return false;
            std::getline(row >> std::ws, identity);
            if (identity.empty()) return false;
        }
    }
    if (input.bad() || identity.empty()) return false;
    std::istringstream row(identity);
    std::string version;
    int profile, zbl, ff, manifold;
    if (!(row >> version >> profile >> zbl >> ff >> manifold) ||
        version != "v1")
        return false;
    const auto read_matrix = [&](auto& matrix, Eigen::Index max_entries) {
        Eigen::Index rows, cols;
        if (!(row >> rows >> cols) || rows < 0 || cols < 0 ||
            rows > max_entries || cols > max_entries ||
            (cols > 0 && rows > max_entries / cols))
            return false;
        matrix.resize(rows, cols);
        for (Eigen::Index i = 0; i < rows; ++i)
            for (Eigen::Index j = 0; j < cols; ++j)
                if (!(row >> matrix(i, j))) return false;
        return matrix.allFinite();
    };
    AtomsConfiguration archived;
    FieldMatrixi frozen;
    if (!read_matrix(archived.atomicNrs, n) || !read_matrix(frozen, n) ||
        !read_matrix(archived.type, n) ||
        !read_matrix(archived.atoms_mov.type, n) ||
        !read_matrix(archived.atoms_froz_active.type, n) ||
        !read_matrix(archived.atoms_froz_active.positions, 3 * n) ||
        !read_matrix(archived.pairtype,
                     static_cast<Eigen::Index>(identity.size())))
        return false;
    for (double& entry: archived.cell)
        if (!(row >> entry) || !std::isfinite(entry)) return false;
    std::string extra;
    if (row >> extra) return false;
    const auto same = [](const auto& a, const auto& b) {
        return a.rows() == b.rows() && a.cols() == b.cols() &&
               (a.template cast<double>().array() ==
                b.template cast<double>().array())
                   .all();
    };
    if (!same(archived.atomicNrs, atoms.atomicNrs) ||
        !same(frozen, atoms.is_frozen) || archived.type.rows() != 1 ||
        archived.type.cols() != n || archived.pairtype.rows() <= 0 ||
        archived.pairtype.rows() != archived.pairtype.cols())
        return false;
    archived.is_frozen = atoms.is_frozen;
    std::map<int, int> elements;
    for (Eigen::Index i = 0; i < n; ++i) {
        const int type = archived.type(0, i);
        const int element = archived.atomicNrs(0, i);
        if (type < 0 || type >= archived.pairtype.rows()) return false;
        const auto [it, inserted] = elements.emplace(type, element);
        if (!inserted && it->second != element) return false;
    }
    std::unordered_map<std::string, Index_t> names;
    for (Eigen::Index i = 0; i < archived.pairtype.rows(); ++i)
        names.emplace("seed:" + std::to_string(i), static_cast<Index_t>(i));
    AtomsConfiguration typed;
    typed.copy(atoms);
    typed.type = archived.type;
    typed.atoms_froz_active.clear();
    initializeAtomsConfiguration(typed.positions, parameters, names, typed);
    if (seedKernelAtomsIdentity(typed) != seedKernelAtomsIdentity(archived))
        return false;
    atoms.copy(typed);
    return true;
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
