// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "GpState.h"

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "../../gpr/ml/GaussianProcessRegression.h"
#include "../../gpr/neb/Session.h"
#include "SeedKernel.h"

namespace gpr::io {
namespace {

static_assert(std::endian::native == std::endian::little,
              "gp-state.npz stores little-endian numpy arrays");

std::uint32_t crc32(const unsigned char* data, std::size_t n)
{
    std::uint32_t crc = 0xffffffffu;
    for (std::size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

void append16(std::vector<unsigned char>& out, std::uint16_t value)
{
    out.push_back(static_cast<unsigned char>(value & 0xffu));
    out.push_back(static_cast<unsigned char>((value >> 8) & 0xffu));
}

void append32(std::vector<unsigned char>& out, std::uint32_t value)
{
    for (int shift = 0; shift < 32; shift += 8)
        out.push_back(static_cast<unsigned char>((value >> shift) & 0xffu));
}

std::uint16_t read16(const std::vector<unsigned char>& in, std::size_t at)
{
    return static_cast<std::uint16_t>(
        in[at] | (static_cast<std::uint16_t>(in[at + 1]) << 8));
}

std::uint32_t read32(const std::vector<unsigned char>& in, std::size_t at)
{
    return static_cast<std::uint32_t>(in[at]) |
           (static_cast<std::uint32_t>(in[at + 1]) << 8) |
           (static_cast<std::uint32_t>(in[at + 2]) << 16) |
           (static_cast<std::uint32_t>(in[at + 3]) << 24);
}

std::string shapeText(const std::vector<Eigen::Index>& shape)
{
    std::ostringstream out;
    out << '(';
    if (shape.size() == 1) {
        out << shape[0] << ',';
    } else {
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i != 0) out << ", ";
            out << shape[i];
        }
    }
    out << ')';
    return out.str();
}

std::vector<unsigned char> npyArray(const std::string& descr,
                                    const std::vector<Eigen::Index>& shape,
                                    const unsigned char* data,
                                    std::size_t nbytes)
{
    const std::string dict =
        "{'descr': '" + descr +
        "', 'fortran_order': False, 'shape': " + shapeText(shape) + ", }";
    const std::size_t preamble = 10 + dict.size() + 1;
    const std::size_t pad = (64 - (preamble % 64)) % 64;
    const std::string header = dict + std::string(pad, ' ') + "\n";
    if (header.size() > 65535)
        throw std::runtime_error("gp-state array header is too long");
    std::vector<unsigned char> out;
    out.reserve(10 + header.size() + nbytes);
    const unsigned char magic[] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    out.insert(out.end(), magic, magic + 8);
    append16(out, static_cast<std::uint16_t>(header.size()));
    out.insert(out.end(), header.begin(), header.end());
    if (nbytes > 0) out.insert(out.end(), data, data + nbytes);
    return out;
}

void writeZip(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<unsigned char>>>&
        members)
{
    std::vector<unsigned char> local;
    struct Central {
        std::string name;
        std::uint32_t crc = 0;
        std::uint32_t size = 0;
        std::uint32_t offset = 0;
    };
    std::vector<Central> central;
    central.reserve(members.size());
    for (const auto& member: members) {
        const std::uint64_t name_bytes = member.first.size();
        const std::uint64_t member_bytes = member.second.size();
        const std::uint64_t local_bytes = local.size();
        const std::uint64_t addition = 30ull + name_bytes + member_bytes;
        if (name_bytes > std::numeric_limits<std::uint16_t>::max() ||
            member_bytes > std::numeric_limits<std::uint32_t>::max() ||
            local_bytes > std::numeric_limits<std::uint32_t>::max() ||
            addition > static_cast<std::uint64_t>(
                           std::numeric_limits<std::uint32_t>::max()) -
                           local_bytes)
            throw std::runtime_error("gp-state.npz member is too large");
        Central entry;
        entry.name = member.first;
        entry.crc = crc32(member.second.data(), member.second.size());
        entry.size = static_cast<std::uint32_t>(member_bytes);
        entry.offset = static_cast<std::uint32_t>(local_bytes);
        append32(local, 0x04034b50u);
        append16(local, 20);
        append16(local, 0);
        append16(local, 0);
        append16(local, 0);
        append16(local, 0);
        append32(local, entry.crc);
        append32(local, entry.size);
        append32(local, entry.size);
        append16(local, static_cast<std::uint16_t>(entry.name.size()));
        append16(local, 0);
        local.insert(local.end(), entry.name.begin(), entry.name.end());
        local.insert(local.end(), member.second.begin(), member.second.end());
        central.push_back(std::move(entry));
    }
    if (local.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("gp-state.npz member is too large");
    const std::uint32_t cd_offset = static_cast<std::uint32_t>(local.size());
    std::vector<unsigned char> directory;
    for (const auto& entry: central) {
        append32(directory, 0x02014b50u);
        append16(directory, 20);
        append16(directory, 20);
        append16(directory, 0);
        append16(directory, 0);
        append16(directory, 0);
        append16(directory, 0);
        append32(directory, entry.crc);
        append32(directory, entry.size);
        append32(directory, entry.size);
        append16(directory, static_cast<std::uint16_t>(entry.name.size()));
        append16(directory, 0);
        append16(directory, 0);
        append16(directory, 0);
        append16(directory, 0);
        append32(directory, 0);
        append32(directory, entry.offset);
        directory.insert(directory.end(), entry.name.begin(), entry.name.end());
    }
    if (central.size() > std::numeric_limits<std::uint16_t>::max() ||
        directory.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("gp-state.npz member is too large");
    const std::uint32_t cd_size = static_cast<std::uint32_t>(directory.size());
    append32(directory, 0x06054b50u);
    append16(directory, 0);
    append16(directory, 0);
    append16(directory, static_cast<std::uint16_t>(central.size()));
    append16(directory, static_cast<std::uint16_t>(central.size()));
    append32(directory, cd_size);
    append32(directory, cd_offset);
    append16(directory, 0);

    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    // A fixed path + ".writing" is shared by every save of this path.
    // Two writers to one path then truncate and rename the same file.
    // Name the temporary with this process and a per-process counter.
    static std::atomic<std::uint64_t> sequence{0};
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = ::getpid();
#endif
    const auto temporary = path + ".writing." + std::to_string(pid) + "." +
                           std::to_string(sequence.fetch_add(1));
    // No later save reuses this name, so a failed save removes its own file.
    try {
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) throw std::runtime_error("could not write " + path);
            if (local.size() >
                    static_cast<std::size_t>(
                        std::numeric_limits<std::streamsize>::max()) ||
                directory.size() >
                    static_cast<std::size_t>(
                        std::numeric_limits<std::streamsize>::max()))
                throw std::runtime_error("gp-state.npz member is too large");
            out.write(reinterpret_cast<const char*>(local.data()),
                      static_cast<std::streamsize>(local.size()));
            out.write(reinterpret_cast<const char*>(directory.data()),
                      static_cast<std::streamsize>(directory.size()));
            out.flush();
            if (!out) throw std::runtime_error("could not write " + path);
            out.close();
            if (!out) throw std::runtime_error("could not write " + path);
        }
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

std::map<std::string, std::vector<unsigned char>> readZip(
    const std::vector<unsigned char>& blob)
{
    std::map<std::string, std::vector<unsigned char>> files;
    std::size_t at = 0;
    while (at + 30 <= blob.size()) {
        if (read32(blob, at) != 0x04034b50u) break;
        const auto flags = read16(blob, at + 6);
        const auto method = read16(blob, at + 8);
        const auto stored_crc = read32(blob, at + 14);
        const auto size = read32(blob, at + 18);
        const auto uncompressed = read32(blob, at + 22);
        const auto name_len = read16(blob, at + 26);
        const auto extra_len = read16(blob, at + 28);
        if (method != 0)
            throw std::runtime_error(
                "gp-state.npz must be stored, not compressed");
        if ((flags & 0x1u) != 0)
            throw std::runtime_error("gp-state.npz is encrypted");
        if ((flags & 0x8u) != 0)
            throw std::runtime_error(
                "gp-state.npz data descriptor is not supported");
        if (uncompressed != size)
            throw std::runtime_error("gp-state.npz size does not match");
        const std::size_t name_at = at + 30;
        if (name_len > blob.size() - name_at ||
            extra_len > blob.size() - name_at - name_len)
            throw std::runtime_error("gp-state.npz is truncated");
        const std::size_t data_at = name_at + name_len + extra_len;
        if (static_cast<std::size_t>(size) > blob.size() - data_at)
            throw std::runtime_error("gp-state.npz is truncated");
        if (crc32(blob.data() + data_at, size) != stored_crc)
            throw std::runtime_error("gp-state.npz checksum does not match");
        const auto inserted = files.emplace(
            std::string(reinterpret_cast<const char*>(blob.data() + name_at),
                        name_len),
            std::vector<unsigned char>(
                blob.begin() + static_cast<std::ptrdiff_t>(data_at),
                blob.begin() + static_cast<std::ptrdiff_t>(data_at + size)));
        if (!inserted.second)
            throw std::runtime_error("gp-state.npz has a duplicate member");
        at = data_at + size;
    }
    if (files.empty()) throw std::runtime_error("gp-state.npz has no arrays");
    return files;
}

struct ParsedNpy {
    std::string descr;
    std::vector<Eigen::Index> shape;
    const unsigned char* data = nullptr;
    std::size_t nbytes = 0;
};

ParsedNpy parseNpy(const std::vector<unsigned char>& bytes,
                   const std::string& name)
{
    if (bytes.size() < 10 || bytes[0] != 0x93 ||
        std::memcmp(bytes.data() + 1, "NUMPY", 5) != 0)
        throw std::runtime_error(name + " is not a numpy array");
    if (bytes[6] != 1 || bytes[7] != 0)
        throw std::runtime_error(name + " has an unsupported numpy version");
    const auto header_len = read16(bytes, 8);
    if (static_cast<std::size_t>(10 + header_len) > bytes.size())
        throw std::runtime_error(name + " header is truncated");
    const std::string header(reinterpret_cast<const char*>(bytes.data() + 10),
                             header_len);
    const auto order_key = header.find("fortran_order");
    if (order_key != std::string::npos) {
        const auto colon =
            header.find(':', order_key + std::strlen("fortran_order"));
        const auto value_at = colon == std::string::npos
                                  ? std::string::npos
                                  : header.find_first_not_of(" \t", colon + 1);
        const bool is_false =
            value_at != std::string::npos &&
            header.compare(value_at, 5, "False") == 0 &&
            (value_at + 5 >= header.size() || header[value_at + 5] == ',' ||
             header[value_at + 5] == ' ' || header[value_at + 5] == '\n' ||
             header[value_at + 5] == '}');
        if (!is_false) throw std::runtime_error(name + " is Fortran-ordered");
    }
    // The key is quoted ('descr': '<f8'), so the search starts after that
    // closing quote. Starting on it would take ": " as the dtype.
    const auto descr_key = header.find("'descr'");
    const auto descr_quote =
        descr_key == std::string::npos
            ? std::string::npos
            : header.find('\'', descr_key + std::strlen("'descr'"));
    const auto descr_end = descr_quote == std::string::npos
                               ? std::string::npos
                               : header.find('\'', descr_quote + 1);
    if (descr_key == std::string::npos || descr_quote == std::string::npos ||
        descr_end == std::string::npos)
        throw std::runtime_error(name + " has no descr");
    ParsedNpy parsed;
    parsed.descr = header.substr(descr_quote + 1, descr_end - descr_quote - 1);
    const auto shape_at = header.find('(', header.find("shape"));
    const auto shape_end = header.find(')', shape_at);
    if (shape_at == std::string::npos || shape_end == std::string::npos)
        throw std::runtime_error(name + " has no shape");
    std::istringstream shape_text(
        header.substr(shape_at + 1, shape_end - shape_at - 1));
    for (std::string token; std::getline(shape_text, token, ',');) {
        if (token.find_first_not_of(" \t") == std::string::npos) continue;
        long long raw = 0;
        try {
            raw = std::stoll(token);
        } catch (const std::out_of_range&) {
            throw std::runtime_error(name + " shape overflows");
        }
        if (raw > std::numeric_limits<Eigen::Index>::max())
            throw std::runtime_error(name + " shape overflows");
        parsed.shape.push_back(static_cast<Eigen::Index>(raw));
    }
    std::size_t count = 1;
    for (const auto dim: parsed.shape) {
        if (dim < 0) throw std::runtime_error(name + " has a negative shape");
        const auto wide = static_cast<std::size_t>(dim);
        if (wide != 0 && count > std::numeric_limits<std::size_t>::max() / wide)
            throw std::runtime_error(name + " shape overflows");
        count *= wide;
    }
    if (count >
        static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()))
        throw std::runtime_error(name + " shape overflows");
    const std::size_t width = parsed.descr == "<f8" || parsed.descr == "<i8"
                                  ? 8
                                  : (parsed.descr == "|u1" ? 1 : 0);
    if (width == 0)
        throw std::runtime_error(name + " has descr " + parsed.descr);
    if (count > std::numeric_limits<std::size_t>::max() / width)
        throw std::runtime_error(name + " shape overflows");
    parsed.nbytes = count * width;
    parsed.data = bytes.data() + 10 + header_len;
    if (10 + header_len + parsed.nbytes != bytes.size())
        throw std::runtime_error(name + " has a trailing payload");
    return parsed;
}

const std::vector<unsigned char>& needMember(
    const std::map<std::string, std::vector<unsigned char>>& files,
    const std::string& name)
{
    const auto found = files.find(name);
    if (found == files.end())
        throw std::runtime_error("gp-state.npz is missing " + name);
    return found->second;
}

double scalarF8(const std::map<std::string, std::vector<unsigned char>>& files,
                const std::string& name)
{
    const auto parsed = parseNpy(needMember(files, name), name);
    if (parsed.descr != "<f8" || parsed.nbytes != sizeof(double))
        throw std::runtime_error(name + " must be one float64");
    double value = 0.0;
    std::memcpy(&value, parsed.data, sizeof(double));
    return value;
}

std::int64_t scalarI64(
    const std::map<std::string, std::vector<unsigned char>>& files,
    const std::string& name)
{
    const auto parsed = parseNpy(needMember(files, name), name);
    if (parsed.descr != "<i8" || parsed.nbytes != sizeof(std::int64_t))
        throw std::runtime_error(name + " must be one int64");
    std::int64_t value = 0;
    std::memcpy(&value, parsed.data, sizeof(value));
    return value;
}

unsigned char scalarU8(
    const std::map<std::string, std::vector<unsigned char>>& files,
    const std::string& name)
{
    const auto parsed = parseNpy(needMember(files, name), name);
    if (parsed.descr != "|u1" || parsed.nbytes != 1)
        throw std::runtime_error(name + " must be one byte");
    return parsed.data[0];
}

FieldMatrixd matrixF8(
    const std::map<std::string, std::vector<unsigned char>>& files,
    const std::string& name)
{
    const auto parsed = parseNpy(needMember(files, name), name);
    if (parsed.descr != "<f8" || parsed.shape.size() != 2)
        throw std::runtime_error(name + " must be a float64 matrix");
    FieldMatrixd matrix(parsed.shape[0], parsed.shape[1]);
    if (parsed.nbytes > 0)
        std::memcpy(matrix.data(), parsed.data, parsed.nbytes);
    return matrix;
}

std::string bytesText(
    const std::map<std::string, std::vector<unsigned char>>& files,
    const std::string& name)
{
    const auto parsed = parseNpy(needMember(files, name), name);
    if (parsed.descr != "|u1")
        throw std::runtime_error(name + " must be bytes");
    return std::string(reinterpret_cast<const char*>(parsed.data),
                       parsed.nbytes);
}

std::vector<unsigned char> f8Scalar(double value)
{
    return npyArray("<f8", {1}, reinterpret_cast<const unsigned char*>(&value),
                    sizeof(value));
}

std::vector<unsigned char> i64Scalar(std::int64_t value)
{
    return npyArray("<i8", {1}, reinterpret_cast<const unsigned char*>(&value),
                    sizeof(value));
}

std::vector<unsigned char> u8Scalar(unsigned char value)
{
    return npyArray("|u1", {1}, &value, 1);
}

std::vector<unsigned char> u8Text(const std::string& text)
{
    return npyArray("|u1", {static_cast<Eigen::Index>(text.size())},
                    reinterpret_cast<const unsigned char*>(text.data()),
                    text.size());
}

std::vector<unsigned char> f8Matrix(const FieldMatrixd& matrix)
{
    return npyArray("<f8", {matrix.rows(), matrix.cols()},
                    reinterpret_cast<const unsigned char*>(matrix.data()),
                    static_cast<std::size_t>(matrix.size()) * sizeof(double));
}

double energyAt(const Observation& observations, Eigen::Index row)
{
    if (observations.E.rows() == observations.R.rows() &&
        observations.E.cols() == 1)
        return observations.E(row, 0);
    if (observations.E.cols() == observations.R.rows() &&
        observations.E.rows() == 1)
        return observations.E(0, row);
    throw std::runtime_error(
        "training energies are neither one column nor one row");
}

Observation normalizedObservations(const Observation& observations)
{
    if (observations.R.rows() == 0) {
        if (observations.G.rows() != 0 ||
            (observations.R.cols() != 0 && observations.G.cols() != 0 &&
             observations.R.cols() != observations.G.cols()))
            throw std::runtime_error(
                "training gradients do not match positions");
        if (observations.E.rows() != 0)
            throw std::runtime_error(
                "training energies are neither one column nor one row");
        // A fitted kernel can sit beside an empty design. E stays one
        // column so the loader's shape check accepts the file.
        Observation out;
        const Eigen::Index cols =
            std::max(observations.R.cols(), observations.G.cols());
        out.R.resize(0, cols);
        out.G.resize(0, cols);
        out.E.resize(0, 1);
        return out;
    }
    if (observations.G.rows() != observations.R.rows() ||
        observations.G.cols() != observations.R.cols())
        throw std::runtime_error("training gradients do not match positions");
    Observation out;
    out.R = observations.R;
    out.G = observations.G;
    out.E.resize(observations.R.rows(), 1);
    for (Eigen::Index row = 0; row < observations.R.rows(); ++row)
        out.E(row, 0) = energyAt(observations, row);
    return out;
}

void copyMatrix(FieldMatrixd& destination, const FieldMatrixd& source)
{
    destination.resize(source.rows(), source.cols());
    if (source.size() > 0)
        std::memcpy(destination.data(), source.data(),
                    static_cast<std::size_t>(source.size()) * sizeof(double));
}

// Replace only the mean token on the seed-kernel `outputTransform` line.
// Scale and the frozen flag stay as `writeSeedKernel` printed them.
std::string kernelTextWithRecordedOutputMean(std::string text, double mean)
{
    const std::string key = "outputTransform ";
    const auto at = text.find(key);
    if (at == std::string::npos) return text;
    const auto value = at + key.size();
    const auto line_end = text.find('\n', value);
    const auto first_space = text.find(' ', value);
    if (first_space == std::string::npos ||
        (line_end != std::string::npos && first_space >= line_end))
        return text;
    std::ostringstream printed;
    printed << std::setprecision(17) << mean;
    text.replace(value, first_space - value, printed.str());
    return text;
}

// The file stores magn_sigma2 in training-target units. A non-unit output
// scale converts that amplitude the same way the likelihood does:
// physical = training * scale^2. A scale that cannot form a finite positive
// square leaves the amplitude unchanged.
double savedOutputScaleSquared(double output_scale) noexcept
{
    if (!std::isfinite(output_scale) || !(output_scale > 0.0)) return 1.0;
    const double squared = output_scale * output_scale;
    return std::isfinite(squared) && squared > 0.0 ? squared : 1.0;
}

}  // namespace

void saveTrainedGpState(const std::string& path,
                        const GaussianProcessRegression& gp,
                        const Observation& observations,
                        const AtomsConfiguration& atoms,
                        std::optional<double> recorded_output_mean)
{
    TrainedGpState state;
    state.observations = normalizedObservations(observations);
    const bool record_mean = recorded_output_mean.has_value() &&
                             std::isfinite(*recorded_output_mean);
    state.output_mean = record_mean ? *recorded_output_mean : gp.outputMean();
    state.output_scale = gp.outputScale();
    state.output_mean_frozen = gp.outputMeanFrozen();
    state.model_profile = static_cast<int>(gp.getModelProfile());
    state.pair_cutoff = atoms.pair_cutoff;
    state.pair_cutoff_width = atoms.pair_cutoff_width;
    try {
        std::ostringstream kernel;
        writeSeedKernel(kernel, gp, atoms);
        state.kernel_text = kernel.str();
        if (record_mean)
            state.kernel_text = kernelTextWithRecordedOutputMean(
                state.kernel_text, *recorded_output_mean);
        state.identity = seedKernelIdentity(gp, atoms);
        const auto& covariance = gp.getSexpAtCovarianceFunction();
        state.magn_sigma2 = covariance.getMagnSigma2();
        state.const_sigma2 =
            gp.getConstantCovarianceFunction().getConstSigma2();
        state.sigma2 = gp.getLikGaussian().getSigma2();
        state.length_scale = covariance.getLengthScaleRef();
        const auto& atomistic = covariance.getAtomisticLengthScaleRef();
        if (atomistic.data() != covariance.getLengthScaleRef().data()) {
            state.atomistic_length_scale = atomistic;
            state.has_atomistic_length_scale = true;
        }
        state.has_pair_kernel = true;
    } catch (const std::invalid_argument&) {
        state.has_pair_kernel = false;
    }

    std::int64_t version = 1;
    std::vector<std::pair<std::string, std::vector<unsigned char>>> members;
    members.emplace_back("format_version.npy", i64Scalar(version));
    members.emplace_back("R.npy", f8Matrix(state.observations.R));
    members.emplace_back("E.npy", f8Matrix(state.observations.E));
    members.emplace_back("G.npy", f8Matrix(state.observations.G));
    members.emplace_back("length_scale.npy", f8Matrix(state.length_scale));
    if (state.has_atomistic_length_scale)
        members.emplace_back("atomistic_length_scale.npy",
                             f8Matrix(state.atomistic_length_scale));
    members.emplace_back("magn_sigma2.npy", f8Scalar(state.magn_sigma2));
    members.emplace_back("const_sigma2.npy", f8Scalar(state.const_sigma2));
    members.emplace_back("sigma2.npy", f8Scalar(state.sigma2));
    members.emplace_back("output_mean.npy", f8Scalar(state.output_mean));
    members.emplace_back("output_scale.npy", f8Scalar(state.output_scale));
    members.emplace_back("output_mean_frozen.npy",
                         u8Scalar(state.output_mean_frozen ? 1 : 0));
    members.emplace_back("pair_cutoff.npy", f8Scalar(state.pair_cutoff));
    members.emplace_back("pair_cutoff_width.npy",
                         f8Scalar(state.pair_cutoff_width));
    members.emplace_back(
        "model_profile.npy",
        i64Scalar(static_cast<std::int64_t>(state.model_profile)));
    members.emplace_back("has_pair_kernel.npy",
                         u8Scalar(state.has_pair_kernel ? 1 : 0));
    members.emplace_back("has_atomistic_length_scale.npy",
                         u8Scalar(state.has_atomistic_length_scale ? 1 : 0));
    members.emplace_back("kernel_text.npy", u8Text(state.kernel_text));
    members.emplace_back("identity.npy", u8Text(state.identity));
    writeZip(path, members);
}

TrainedGpState loadTrainedGpState(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("could not read " + path);
    in.seekg(0, std::ios::end);
    const std::streamoff length = in.tellg();
    if (!in || length < 0) throw std::runtime_error("could not read " + path);
    if (static_cast<std::uint64_t>(length) >
        static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("could not read " + path);
    in.clear();
    in.seekg(0, std::ios::beg);
    if (!in) throw std::runtime_error("could not read " + path);
    std::vector<unsigned char> blob(static_cast<std::size_t>(length));
    if (length > 0) {
        in.read(reinterpret_cast<char*>(blob.data()),
                static_cast<std::streamsize>(length));
        if (in.bad() || in.gcount() != static_cast<std::streamsize>(length))
            throw std::runtime_error("could not read " + path);
    }
    const auto files = readZip(blob);
    if (scalarI64(files, "format_version.npy") != 1)
        throw std::runtime_error("unsupported gp-state.npz version");
    TrainedGpState state;
    state.observations.R = matrixF8(files, "R.npy");
    state.observations.E = matrixF8(files, "E.npy");
    state.observations.G = matrixF8(files, "G.npy");
    state.length_scale = matrixF8(files, "length_scale.npy");
    state.has_atomistic_length_scale =
        scalarU8(files, "has_atomistic_length_scale.npy") != 0;
    if (state.has_atomistic_length_scale)
        state.atomistic_length_scale =
            matrixF8(files, "atomistic_length_scale.npy");
    state.magn_sigma2 = scalarF8(files, "magn_sigma2.npy");
    state.const_sigma2 = scalarF8(files, "const_sigma2.npy");
    state.sigma2 = scalarF8(files, "sigma2.npy");
    state.output_mean = scalarF8(files, "output_mean.npy");
    state.output_scale = scalarF8(files, "output_scale.npy");
    state.output_mean_frozen = scalarU8(files, "output_mean_frozen.npy") != 0;
    state.pair_cutoff = scalarF8(files, "pair_cutoff.npy");
    state.pair_cutoff_width = scalarF8(files, "pair_cutoff_width.npy");
    const auto profile = scalarI64(files, "model_profile.npy");
    if (profile > static_cast<std::int64_t>(std::numeric_limits<int>::max()) ||
        profile < static_cast<std::int64_t>(std::numeric_limits<int>::min()))
        throw std::runtime_error("model_profile.npy is out of range");
    state.model_profile = static_cast<int>(profile);
    state.has_pair_kernel = scalarU8(files, "has_pair_kernel.npy") != 0;
    state.kernel_text = bytesText(files, "kernel_text.npy");
    state.identity = bytesText(files, "identity.npy");
    if (state.observations.R.rows() != state.observations.E.rows() ||
        state.observations.R.rows() != state.observations.G.rows() ||
        state.observations.E.cols() != 1 ||
        state.observations.G.cols() != state.observations.R.cols())
        throw std::runtime_error("gp-state.npz observations do not match");
    return state;
}

TrainedGpState observationState(const Observation& observations)
{
    TrainedGpState state;
    state.observations = normalizedObservations(observations);
    state.output_scale = 1.0;
    return state;
}

bool applyTrainedGpState(GaussianProcessRegression& gp,
                         const TrainedGpState& state,
                         const AtomsConfiguration& atoms, bool require_identity)
{
    if (!state.has_pair_kernel || state.kernel_text.empty()) return false;
    std::istringstream kernel(state.kernel_text);
    if (!readSeedKernel(kernel, gp, atoms, require_identity)) return false;
    auto& covariance = gp.getSexpAtCovarianceFunction();
    covariance.setMagnSigma2(state.magn_sigma2);
    gp.getConstantCovarianceFunction().setConstSigma2(state.const_sigma2);
    gp.getLikGaussian().setSigma2(state.sigma2);
    gp.restoreOutputTransform(state.output_mean, state.output_scale,
                              state.output_mean_frozen);
    // The file stores the training diagonal. getSigma2 is the physical
    // variance, the training diagonal times the squared output scale, and
    // is what a later RFF build and resolution admission read. The scale
    // has to be restored first so that product uses the saved coordinates.
    gp.restorePhysicalLikelihoodNoise();
    copyMatrix(covariance.getLengthScaleRef(), state.length_scale);
    if (state.has_atomistic_length_scale &&
        covariance.getAtomisticLengthScaleRef().data() !=
            covariance.getLengthScaleRef().data())
        copyMatrix(covariance.getAtomisticLengthScaleRef(),
                   state.atomistic_length_scale);
    gp.markHyperparametersFitted();
    return true;
}

void refuseNonFiniteSeedRows(const Observation& observations,
                             Eigen::Index expected_cols)
{
    if (static_cast<std::uint64_t>(observations.R.rows()) >
        static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("gp-state.npz has too many observations");
    if (observations.R.rows() > 0 && expected_cols >= 0 &&
        observations.R.cols() != expected_cols)
        throw std::runtime_error(
            "gp-state.npz coordinates do not match this search (" +
            std::to_string(observations.R.cols()) +
            " columns, this search has " + std::to_string(expected_cols) + ")");
    int kept = 0;
    int dropped = 0;
    for (Eigen::Index row = 0; row < observations.R.rows(); ++row) {
        const Eigen::VectorXd positions = observations.R.row(row).transpose();
        const Eigen::VectorXd gradient =
            observations.G.rows() > row ? observations.G.row(row).transpose()
                                        : Eigen::VectorXd();
        const bool energy_ok = observations.E.rows() > row &&
                               observations.E.cols() > 0 &&
                               std::isfinite(observations.E(row, 0));
        if (gradient.size() != positions.size() || !positions.allFinite() ||
            !gradient.allFinite() || !energy_ok)
            ++dropped;
        else
            ++kept;
    }
    if (dropped > 0)
        throw std::runtime_error("gp-state.npz: kept " + std::to_string(kept) +
                                 " observation(s), dropped " +
                                 std::to_string(dropped) +
                                 " non-finite row(s)");
}

void noteLocalKernel(neb::ActiveLearningSession& session,
                     const TrainedGpState& state)
{
    if (!(std::isfinite(state.magn_sigma2) && state.magn_sigma2 > 0.0)) return;
    double log_sum = 0.0;
    int count = 0;
    const double* scales = state.length_scale.data();
    for (Eigen::Index i = 0; i < state.length_scale.size(); ++i) {
        const double ell = scales[i];
        if (std::isfinite(ell) && ell > 0.0) {
            log_sum += std::log(ell);
            ++count;
        }
    }
    if (count == 0) return;
    // The local Cartesian kernel multiplies physical energies. Its signal
    // variance is the saved amplitude in those units. The length scale stays
    // the geometric mean of the saved length scales.
    const double physical =
        state.magn_sigma2 * savedOutputScaleSquared(state.output_scale);
    session.noteLocalKernelSeed(physical,
                                std::exp(log_sum / static_cast<double>(count)));
}

int seedSession(neb::ActiveLearningSession& session,
                const TrainedGpState& state, bool require_identity,
                Eigen::Index expected_cols)
{
    const auto& observations = state.observations;
    // Each row is checked against the session's expected width. The stored
    // matrix width is not that number: a concatenated seed keeps the first
    // block's column count.
    const Eigen::Index session_cols = session.training_obs.R.rows() > 0
                                          ? session.training_obs.R.cols()
                                          : Eigen::Index(-1);
    for (Eigen::Index row = 0; row < observations.R.rows(); ++row) {
        const Eigen::Index row_cols = observations.R.row(row).size();
        const Eigen::Index grad_cols = row < observations.G.rows()
                                           ? observations.G.row(row).size()
                                           : Eigen::Index(-1);
        const Eigen::Index want =
            expected_cols >= 0 ? expected_cols : session_cols;
        if (want >= 0 && (row_cols != want || grad_cols != want))
            throw std::runtime_error(
                "gp-state.npz coordinates do not match this search (" +
                std::to_string(row_cols) + " columns, this search has " +
                std::to_string(want) + ")");
        if (expected_cols >= 0 && session_cols >= 0 && row_cols != session_cols)
            throw std::runtime_error(
                "gp-state.npz coordinates do not match this search (" +
                std::to_string(row_cols) + " columns, this search has " +
                std::to_string(session_cols) + ")");
    }
    refuseNonFiniteSeedRows(observations, -1);
    const int kept = static_cast<int>(observations.R.rows());
    for (Eigen::Index row = 0; row < observations.R.rows(); ++row) {
        const Eigen::VectorXd positions = observations.R.row(row).transpose();
        const Eigen::VectorXd gradient = observations.G.row(row).transpose();
        session.appendObservation(positions, observations.E(row, 0), gradient,
                                  neb::ObservationRetention::AlreadyRecorded);
    }
    session.notePriorObservations(kept);
    noteLocalKernel(session, state);
    if (state.has_pair_kernel) {
        session.setAfterInitialise(
            [state, require_identity](GaussianProcessRegression& gp,
                                      const AtomsConfiguration& atoms,
                                      const Observation& training) {
                if (!applyTrainedGpState(gp, state, atoms, require_identity)) {
                    std::cerr << "saved GP kernel does not match this search; "
                                 "seed observations were loaded\n";
                    return false;
                }
                if (training.R.rows() > 0) gp.updateModelWithFullData(training);
                return true;
            });
    }
    return kept;
}

std::string resolveGpStatePath(const std::string& spec, bool restart)
{
    namespace fs = std::filesystem;
    const fs::path path(spec);
    std::error_code error;
    if (restart && fs::is_directory(path, error)) {
        const auto file = path / "gp-state.npz";
        if (!fs::is_regular_file(file))
            throw std::runtime_error("no gp-state.npz in " + spec);
        return file.string();
    }
    if (fs::is_regular_file(path, error)) {
        if (!restart || path.filename() == "gp-state.npz") return path.string();
        const auto sibling = path.parent_path() / "gp-state.npz";
        if (fs::is_regular_file(sibling)) return sibling.string();
        throw std::runtime_error("no gp-state.npz beside " + spec);
    }
    throw std::runtime_error("could not read GP state from " + spec);
}

std::string outputDirectory(const std::string& output_path)
{
    const auto parent = std::filesystem::path(output_path).parent_path();
    if (parent.empty()) return ".";
    return parent.string();
}

}  // namespace gpr::io
