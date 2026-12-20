// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "SeedKernel.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <istream>
#include <locale>
#include <map>
#include <memory>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../gpr/auxiliary/PairCutoff.h"
#include "../../gpr/ml/GaussianProcessRegression.h"
#include "ReadConLoader.h"

namespace gpr::io {

namespace {

// Numeric seed text is a portable dot-decimal record. A global locale that
// treats '.' as a thousands separator would turn 1.234 into 1234.
struct ClassicNumericFormat {
    std::ios_base& stream;
    std::locale saved;
    explicit ClassicNumericFormat(std::ios_base& stream)
        : stream(stream), saved(stream.getloc())
    {
        stream.imbue(std::locale::classic());
    }
    ~ClassicNumericFormat()
    {
        stream.imbue(saved);
    }
    ClassicNumericFormat(const ClassicNumericFormat&) = delete;
    ClassicNumericFormat& operator=(const ClassicNumericFormat&) = delete;
};

}  // namespace

/// Atomic descriptor identity; moving positions belong to the observations.
std::string seedKernelAtomsIdentity(const AtomsConfiguration& atoms)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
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

namespace {

std::string kernelIdentity(const GaussianProcessRegression& gp,
                           const AtomsConfiguration& atoms, bool chart,
                           bool heat, bool components)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << (components ? "v2 " : "v1 ")
        << static_cast<int>(gp.getModelProfile()) << ' '
        << gp.getUseZBLPriorMean() << ' ' << gp.getUseFFPriorMean() << ' '
        << chart;
    if (components) out << ' ' << heat;
    out << seedKernelAtomsIdentity(atoms);
    return out.str();
}

void writeChart(std::ostream& out,
                const geometry::InternalCoordinateChart& chart)
{
    const auto& coordinates = chart.internalCoordinates();
    out << "chart " << coordinates.numAtoms() << ' '
        << coordinates.movingAtoms().size();
    for (const char moving: coordinates.movingAtoms())
        out << ' ' << (moving != 0);
    for (Eigen::Index i = 0; i < chart.anchor().size(); ++i)
        out << ' ' << chart.anchor()(i);
    for (const double cell: coordinates.cell())
        out << ' ' << cell;
    out << ' ' << coordinates.primitives().size();
    for (const auto& primitive: coordinates.primitives()) {
        out << ' ' << static_cast<int>(primitive.kind);
        for (const int atom: primitive.atoms)
            out << ' ' << atom;
        for (Eigen::Index axis = 0; axis < 3; ++axis)
            out << ' ' << primitive.reference(axis);
    }
    out << '\n';
}

std::shared_ptr<const geometry::InternalCoordinateChart> readChart(
    std::istream& row, Eigen::Index moving_atoms, std::size_t line_size)
{
    int atom_count = 0;
    std::size_t mask_count = 0;
    if (!(row >> atom_count >> mask_count) || atom_count != moving_atoms ||
        atom_count <= 0 || (mask_count != 0 && mask_count != moving_atoms))
        return {};
    std::vector<char> mask(mask_count);
    for (auto& moving: mask) {
        int value = -1;
        if (!(row >> value) || (value != 0 && value != 1)) return {};
        moving = static_cast<char>(value);
    }
    Eigen::VectorXd anchor(3 * moving_atoms);
    for (Eigen::Index i = 0; i < anchor.size(); ++i)
        if (!(row >> anchor(i))) return {};
    std::array<double, 9> cell{};
    for (double& value: cell)
        if (!(row >> value) || !std::isfinite(value)) return {};
    std::size_t primitive_count = 0;
    if (!(row >> primitive_count) || primitive_count == 0 ||
        primitive_count > line_size / 8)
        return {};
    std::vector<geometry::PrimitiveInternal> primitives(primitive_count);
    for (auto& primitive: primitives) {
        int kind = -1;
        if (!(row >> kind) || kind < 0 ||
            kind > static_cast<int>(geometry::PrimitiveKind::LinearBend))
            return {};
        primitive.kind = static_cast<geometry::PrimitiveKind>(kind);
        for (int& atom: primitive.atoms)
            if (!(row >> atom)) return {};
        for (Eigen::Index axis = 0; axis < 3; ++axis)
            if (!(row >> primitive.reference(axis))) return {};
        if (!primitive.reference.allFinite()) return {};
    }
    auto internals = std::make_shared<const geometry::InternalCoordinateSet>(
        atom_count, std::move(mask), std::move(primitives), cell);
    auto chart = std::make_shared<const geometry::InternalCoordinateChart>(
        std::move(internals), std::move(anchor));
    return chart->valid() ? chart : nullptr;
}

std::shared_ptr<const GeodesicHeatEnergyForceKernel> readHeat(
    std::istream& row, const AtomsConfiguration& atoms, std::size_t line_size)
{
    double weight = -1.0;
    Eigen::Index metric_count = 0, rows = 0, columns = 0;
    if (!(row >> weight >> metric_count) || !(weight > 0.0) ||
        !std::isfinite(weight) || metric_count != atoms.n_pt ||
        metric_count <= 0)
        return {};
    FieldMatrixd metric(1, metric_count);
    for (Eigen::Index i = 0; i < metric_count; ++i)
        if (!(row >> metric(0, i))) return {};
    if (!(row >> rows >> columns) || rows <= 0 ||
        columns != 3 * atoms.atoms_mov.type.size() || columns <= 0 ||
        static_cast<std::size_t>(rows) >
            line_size / static_cast<std::size_t>(columns))
        return {};
    Coord reference(rows, columns);
    for (Eigen::Index i = 0; i < rows; ++i)
        for (Eigen::Index j = 0; j < columns; ++j)
            if (!(row >> reference(i, j))) return {};
    return std::make_shared<const GeodesicHeatEnergyForceKernel>(
        reference, atoms, metric, weight);
}

}  // namespace

std::string seedKernelIdentity(const GaussianProcessRegression& gp,
                               const AtomsConfiguration& atoms)
{
    if (gp.atomicEnvironmentModelEnabled())
        throw std::invalid_argument(
            "atomic environment parameters cannot use the pair seed-kernel "
            "format");
    const auto& covariance = gp.getSexpAtCovarianceFunction();
    const bool chart = covariance.usesManifoldChart();
    const bool heat = covariance.usesGeodesicHeatKernel();
    return kernelIdentity(gp, atoms, chart, heat, chart || heat);
}

/// Restore a saved type map before GP initialization. Physical composition,
/// frozen geometry, cell, and the rebuilt pair ordering must match exactly.
/// Kernel parameters and model-profile compatibility are checked separately
/// by readSeedKernel after the destination GP is initialized.
bool readSeedKernelAtomTypes(std::istream& input, AtomsConfiguration& atoms,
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
    row.imbue(std::locale::classic());
    std::string version;
    int profile, zbl, ff, manifold, heat = 0;
    if (!(row >> version >> profile >> zbl >> ff >> manifold) ||
        (version != "v1" && version != "v2"))
        return false;
    if (version == "v2" && (!(row >> heat) || (heat != 0 && heat != 1)))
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

void writeSeedKernel(std::ostream& out, const GaussianProcessRegression& gp,
                     const AtomsConfiguration& atoms)
{
    if (gp.atomicEnvironmentModelEnabled())
        throw std::invalid_argument(
            "atomic environment parameters cannot use the pair seed-kernel "
            "format");
    const ClassicNumericFormat classic_out(out);
    const auto& covariance = gp.getSexpAtCovarianceFunction();
    const auto& lengths = covariance.getLengthScaleRef();
    const auto& chart = covariance.manifoldChart();
    const auto& heat = covariance.geodesicHeatKernel();
    out << std::setprecision(17);
    if (chart || heat)
        out << "components 1 " << static_cast<bool>(chart) << ' '
            << static_cast<bool>(heat) << '\n';
    out << "magnSigma2 " << covariance.getMagnSigma2() << '\n'
        << "constSigma2 " << gp.getConstantCovarianceFunction().getConstSigma2()
        << '\n'
        << "sigma2 " << gp.getLikGaussian().getSigma2() << '\n'
        << "pairCutoff " << covariance.getConfInfo().pair_cutoff << ' '
        << covariance.getConfInfo().pair_cutoff_width << '\n'
        << "lengthScale " << lengths.size();
    for (Eigen::Index i = 0; i < lengths.size(); ++i)
        out << ' ' << lengths.data()[i];
    out << "\noutputTransform " << gp.outputMean() << ' ' << gp.outputScale()
        << ' ' << gp.outputMeanFrozen() << "\nidentity "
        << seedKernelIdentity(gp, atoms) << '\n';
    if (chart) {
        const auto& pair_lengths = covariance.getAtomisticLengthScaleRef();
        out << "atomisticLengthScale " << pair_lengths.size();
        for (Eigen::Index i = 0; i < pair_lengths.size(); ++i)
            out << ' ' << pair_lengths.data()[i];
        out << '\n';
        writeChart(out, *chart);
    }
    if (heat) {
        const auto& metric = heat->atomisticLengthScales();
        const auto& reference = heat->referencePath();
        out << "heat " << heat->covarianceWeight() << ' ' << metric.size();
        for (Eigen::Index i = 0; i < metric.size(); ++i)
            out << ' ' << metric.data()[i];
        out << ' ' << reference.rows() << ' ' << reference.cols();
        for (Eigen::Index i = 0; i < reference.rows(); ++i)
            for (Eigen::Index j = 0; j < reference.cols(); ++j)
                out << ' ' << reference(i, j);
        out << '\n';
    }
    if (!out) throw std::runtime_error("could not write seed kernel");
}

/// Validate the complete seed before changing any model parameter.
bool readSeedKernel(std::istream& input, GaussianProcessRegression& gp,
                    const AtomsConfiguration& atoms, bool require_identity,
                    bool preserve_source_noise)
{
    if (gp.atomicEnvironmentModelEnabled()) return false;
    double magnitude = -1.0, constant = -1.0;
    double source_noise = -1.0;
    double pair_cutoff = 0.0, pair_cutoff_width = 0.0;
    double mean = gp.outputMean(), scale = gp.outputScale();
    int frozen_mean = gp.outputMeanFrozen();
    std::vector<double> lengths, atomistic_lengths;
    std::shared_ptr<const geometry::InternalCoordinateChart> chart;
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> heat;
    int chart_present = 0, heat_present = 0;
    std::set<std::string> seen;
    std::string line, identity;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        std::string key;
        if (!(row >> key)) continue;
        if (!seen.insert(key).second) return false;
        if (key == "identity") {
            std::getline(row >> std::ws, identity);
            if (identity.empty()) return false;
            continue;
        }
        if (key == "components") {
            int version = 0;
            if (!(row >> version >> chart_present >> heat_present) ||
                version != 1 || (chart_present != 0 && chart_present != 1) ||
                (heat_present != 0 && heat_present != 1))
                return false;
        } else if (key == "chart") {
            try {
                chart =
                    readChart(row, atoms.atoms_mov.type.size(), line.size());
            } catch (const std::exception&) {
                return false;
            }
            if (!chart) return false;
        } else if (key == "heat") {
            try {
                heat = readHeat(row, atoms, line.size());
            } catch (const std::exception&) {
                return false;
            }
            if (!heat) return false;
        } else if (key == "magnSigma2") {
            row >> magnitude;
        } else if (key == "constSigma2") {
            row >> constant;
        } else if (key == "lengthScale" || key == "atomisticLengthScale") {
            std::size_t count = 0;
            row >> count;
            if (!row || count == 0 || (count != 1 && count != atoms.n_pt))
                return false;
            auto& values = key == "lengthScale" ? lengths : atomistic_lengths;
            values.resize(count);
            for (auto& length: values)
                row >> length;
        } else if (key == "outputTransform") {
            row >> mean >> scale >> frozen_mean;
        } else if (key == "sigma2") {
            row >> source_noise;
            if (!std::isfinite(source_noise) || source_noise < 0.0)
                return false;
        } else if (key == "pairCutoff") {
            row >> pair_cutoff >> pair_cutoff_width;
            try {
                (void)PairCutoff(pair_cutoff, pair_cutoff_width);
            } catch (const std::invalid_argument&) {
                return false;
            }
        } else {
            return false;
        }
        if (!row) return false;
        std::string extra;
        if (row >> extra) return false;
    }
    // An absent cutoff record denotes the unbounded descriptor. A seed
    // changes fitted parameters, not the destination's descriptor domain.
    const auto& descriptor = gp.getSexpAtCovarianceFunction().getConfInfo();
    if (pair_cutoff != atoms.pair_cutoff ||
        pair_cutoff_width != atoms.pair_cutoff_width ||
        pair_cutoff != descriptor.pair_cutoff ||
        pair_cutoff_width != descriptor.pair_cutoff_width)
        return false;
    const bool components = seen.count("components") != 0;
    if (static_cast<bool>(chart) != (chart_present != 0) ||
        static_cast<bool>(heat) != (heat_present != 0) ||
        (!components && (chart || heat || !atomistic_lengths.empty())) ||
        (components &&
         (!seen.count("identity") || !seen.count("outputTransform"))) ||
        (chart && atomistic_lengths.size() != atoms.n_pt) ||
        (!chart && !atomistic_lengths.empty()))
        return false;
    if (!identity.empty() &&
        identity != kernelIdentity(gp, atoms, static_cast<bool>(chart),
                                   static_cast<bool>(heat), components))
        return false;
    if (input.bad() || (require_identity && !seen.count("identity")) ||
        (seen.count("identity") && !seen.count("outputTransform")) ||
        lengths.size() != (chart ? 1 : atoms.n_pt) || lengths.empty() ||
        !std::isfinite(magnitude) || magnitude <= 0.0 ||
        !std::isfinite(constant) || constant < 0.0 || !std::isfinite(mean) ||
        !std::isfinite(scale) || scale <= 0.0 ||
        (frozen_mean != 0 && frozen_mean != 1))
        return false;
    for (const double length: lengths)
        if (!std::isfinite(length) || length <= 0.0) return false;
    for (const double length: atomistic_lengths)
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
    auto& covariance = gp.getSexpAtCovarianceFunction();
    covariance.clearManifoldChart();
    gp.clearGeodesicHeatPrior();
    gp.restoreOutputTransform(mean, scale, frozen_mean != 0);
    if (preserve_source_noise)
        (void)gp.setLikelihoodNoiseVariance(physical_noise);
    else
        gp.getLikGaussian().setSigma2(training_noise);
    covariance.setMagnSigma2(magnitude);
    gp.getConstantCovarianceFunction().setConstSigma2(constant);
    const auto& pair_lengths = chart ? atomistic_lengths : lengths;
    covariance.getAtomisticLengthScaleRef().resize(1, pair_lengths.size());
    std::copy(pair_lengths.begin(), pair_lengths.end(),
              covariance.getAtomisticLengthScaleRef().data());
    if (chart) gp.setInternalCoordinateChart(std::move(chart), lengths.front());
    if (heat) gp.setGeodesicHeatPrior(std::move(heat));
    // The archive kernel is the band's fitted maximum-evidence kernel for
    // these rows; the destination starts from a fitted state.
    gp.markHyperparametersFitted();
    return true;
}

}  // namespace gpr::io
