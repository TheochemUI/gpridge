// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "OuterIterCompositionTrace.h"

#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace gpr {
namespace neb {
namespace {

void writeBool(std::ostream& os, const char* key, bool v)
{
    os << key << ' ' << (v ? 1 : 0) << '\n';
}

void writeInt(std::ostream& os, const char* key, int v)
{
    os << key << ' ' << v << '\n';
}

void writeDouble(std::ostream& os, const char* key, double v)
{
    // 17 significant digits: enough for round-trip of IEEE-754 binary64 on
    // the same platform; no locale dependency (classic "C" stream).
    os << key << ' ' << std::scientific << std::setprecision(17) << v << '\n';
    os << std::defaultfloat;
}

bool expectKey(std::istream& is, const std::string& want, std::string* error)
{
    std::string key;
    if (!(is >> key)) {
        if (error) *error = "unexpected EOF looking for key '" + want + "'";
        return false;
    }
    if (key != want) {
        if (error) *error = "expected key '" + want + "', got '" + key + "'";
        return false;
    }
    return true;
}

bool readBool(std::istream& is, const std::string& key, bool& out,
              std::string* error)
{
    if (!expectKey(is, key, error)) return false;
    int v = 0;
    if (!(is >> v) || (v != 0 && v != 1)) {
        if (error) *error = "bad bool for " + key;
        return false;
    }
    out = (v != 0);
    return true;
}

bool readInt(std::istream& is, const std::string& key, int& out,
             std::string* error)
{
    if (!expectKey(is, key, error)) return false;
    if (!(is >> out)) {
        if (error) *error = "bad int for " + key;
        return false;
    }
    return true;
}

bool readDouble(std::istream& is, const std::string& key, double& out,
                std::string* error)
{
    if (!expectKey(is, key, error)) return false;
    if (!(is >> out)) {
        if (error) *error = "bad double for " + key;
        return false;
    }
    return true;
}

void writeRecord(std::ostream& os, const OuterIterCompositionTraceRecord& rec)
{
    os << "---\n";
    writeInt(os, "outer_idx", rec.outer_idx);
    writeInt(os, "oracle_target_image", rec.oracle_target_image);
    writeDouble(os, "barrier_estimate", rec.barrier_estimate);
    writeInt(os, "ci_index", rec.ci_index);
    writeDouble(os, "max_oracle_force", rec.max_oracle_force);
    writeInt(os, "n_uneval", rec.n_uneval);
    writeBool(os, "ci_active", rec.ci_active);
    writeBool(os, "cert.n_uneval_zero", rec.certificates.n_uneval_zero);
    writeBool(os, "cert.mep_force_ok", rec.certificates.mep_force_ok);
    writeBool(os, "cert.ci_force_ok", rec.certificates.ci_force_ok);
    writeBool(os, "cert.true_saddle_energy",
              rec.certificates.true_saddle_energy);
    writeBool(os, "cert.ci_adjacent_perp", rec.certificates.ci_adjacent_perp);
    writeBool(os, "cert.force_tolerance", rec.certificates.force_tolerance);
    writeBool(os, "cert.certified_ci_only_branch",
              rec.certificates.certified_ci_only_branch);
    writeBool(os, "cert.certified_full_band_branch",
              rec.certificates.certified_full_band_branch);
    writeBool(os, "cert.certified_hook_branch",
              rec.certificates.certified_hook_branch);
    writeInt(os, "theta_n", static_cast<int>(rec.theta.size()));
    for (std::size_t i = 0; i < rec.theta.size(); ++i) {
        std::ostringstream key;
        key << "theta_" << i;
        writeDouble(os, key.str().c_str(), rec.theta[i]);
    }
}

bool readRecord(std::istream& is, OuterIterCompositionTraceRecord& rec,
                std::string* error)
{
    std::string sep;
    if (!(is >> sep)) {
        if (error) *error = "missing record separator";
        return false;
    }
    if (sep != "---") {
        if (error) *error = "expected '---', got '" + sep + "'";
        return false;
    }
    if (!readInt(is, "outer_idx", rec.outer_idx, error)) return false;
    if (!readInt(is, "oracle_target_image", rec.oracle_target_image, error))
        return false;
    if (!readDouble(is, "barrier_estimate", rec.barrier_estimate, error))
        return false;
    if (!readInt(is, "ci_index", rec.ci_index, error)) return false;
    if (!readDouble(is, "max_oracle_force", rec.max_oracle_force, error))
        return false;
    if (!readInt(is, "n_uneval", rec.n_uneval, error)) return false;
    if (!readBool(is, "ci_active", rec.ci_active, error)) return false;
    if (!readBool(is, "cert.n_uneval_zero", rec.certificates.n_uneval_zero,
                  error))
        return false;
    if (!readBool(is, "cert.mep_force_ok", rec.certificates.mep_force_ok,
                  error))
        return false;
    if (!readBool(is, "cert.ci_force_ok", rec.certificates.ci_force_ok, error))
        return false;
    if (!readBool(is, "cert.true_saddle_energy",
                  rec.certificates.true_saddle_energy, error))
        return false;
    if (!readBool(is, "cert.ci_adjacent_perp",
                  rec.certificates.ci_adjacent_perp, error))
        return false;
    if (!readBool(is, "cert.force_tolerance", rec.certificates.force_tolerance,
                  error))
        return false;
    if (!readBool(is, "cert.certified_ci_only_branch",
                  rec.certificates.certified_ci_only_branch, error))
        return false;
    if (!readBool(is, "cert.certified_full_band_branch",
                  rec.certificates.certified_full_band_branch, error))
        return false;
    if (!readBool(is, "cert.certified_hook_branch",
                  rec.certificates.certified_hook_branch, error))
        return false;
    int theta_n = 0;
    if (!readInt(is, "theta_n", theta_n, error)) return false;
    if (theta_n < 0 || theta_n > 1'000'000) {
        if (error) *error = "theta_n out of range";
        return false;
    }
    rec.theta.resize(static_cast<std::size_t>(theta_n));
    for (int i = 0; i < theta_n; ++i) {
        std::ostringstream key;
        key << "theta_" << i;
        if (!readDouble(is, key.str(), rec.theta[static_cast<std::size_t>(i)],
                        error))
            return false;
    }
    return true;
}

}  // namespace

std::string formatCompositionTrace(
    const std::vector<OuterIterCompositionTraceRecord>& records)
{
    std::ostringstream os;
    os << "# gpr_optim outer-iter composition trace v"
       << kCompositionTraceFormatVersion << '\n';
    os << "# Deterministic; no timestamps/pointers. Regenerate with "
          "GPR_REGEN_GOLDEN=1.\n";
    writeInt(os, "version", kCompositionTraceFormatVersion);
    writeInt(os, "n_records", static_cast<int>(records.size()));
    for (const auto& rec: records)
        writeRecord(os, rec);
    return os.str();
}

bool parseCompositionTrace(const std::string& text,
                           std::vector<OuterIterCompositionTraceRecord>& out,
                           std::string* error)
{
    out.clear();
    std::istringstream is(text);
    // Skip comment lines.
    std::string line;
    std::string body;
    while (std::getline(is, line)) {
        std::size_t i = 0;
        while (i < line.size() &&
               std::isspace(static_cast<unsigned char>(line[i])))
            ++i;
        if (i < line.size() && line[i] == '#') continue;
        body += line;
        body += '\n';
    }
    std::istringstream bs(body);
    int version = 0;
    int n_records = 0;
    if (!readInt(bs, "version", version, error)) return false;
    if (version != kCompositionTraceFormatVersion) {
        if (error)
            *error = "unsupported composition trace version " +
                     std::to_string(version);
        return false;
    }
    if (!readInt(bs, "n_records", n_records, error)) return false;
    if (n_records < 0 || n_records > 1'000'000) {
        if (error) *error = "n_records out of range";
        return false;
    }
    out.reserve(static_cast<std::size_t>(n_records));
    for (int i = 0; i < n_records; ++i) {
        OuterIterCompositionTraceRecord rec;
        if (!readRecord(bs, rec, error)) return false;
        out.push_back(std::move(rec));
    }
    return true;
}

bool writeCompositionTraceFile(
    const std::string& path,
    const std::vector<OuterIterCompositionTraceRecord>& records)
{
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs << formatCompositionTrace(records);
    return static_cast<bool>(ofs);
}

bool readCompositionTraceFile(const std::string& path,
                              std::vector<OuterIterCompositionTraceRecord>& out,
                              std::string* error)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (error) *error = "cannot open " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return parseCompositionTrace(ss.str(), out, error);
}

bool compositionTracesTextuallyEqual(
    const std::vector<OuterIterCompositionTraceRecord>& a,
    const std::vector<OuterIterCompositionTraceRecord>& b)
{
    return formatCompositionTrace(a) == formatCompositionTrace(b);
}

bool compositionTracesNumericallyClose(
    const std::vector<OuterIterCompositionTraceRecord>& got,
    const std::vector<OuterIterCompositionTraceRecord>& expected, double rtol,
    double atol, std::string* mismatch)
{
    auto fail = [&](const std::string& why) {
        if (mismatch != nullptr) *mismatch = why;
        return false;
    };
    if (got.size() != expected.size()) {
        return fail("record count " + std::to_string(got.size()) + " vs " +
                    std::to_string(expected.size()));
    }
    auto close = [&](double g, double e, const char* field, std::size_t i) {
        const double diff = std::abs(g - e);
        const double bound = atol + rtol * std::abs(e);
        if (diff <= bound) return true;
        std::ostringstream os;
        os << "record " << i << " field " << field << ": "
           << std::setprecision(17) << g << " vs " << e << " (|diff|=" << diff
           << " > " << bound << ")";
        return fail(os.str());
    };
    for (std::size_t i = 0; i < got.size(); ++i) {
        const auto& g = got[i];
        const auto& e = expected[i];
        // Structural / decision fields: exact.
        auto eq_int = [&](long long a, long long b, const char* field) {
            if (a == b) return true;
            return fail("record " + std::to_string(i) + " field " + field +
                        ": " + std::to_string(a) + " vs " + std::to_string(b));
        };
        if (!eq_int(g.outer_idx, e.outer_idx, "outer_idx")) return false;
        if (!eq_int(g.oracle_target_image, e.oracle_target_image,
                    "oracle_target_image"))
            return false;
        if (!eq_int(g.ci_index, e.ci_index, "ci_index")) return false;
        if (!eq_int(g.n_uneval, e.n_uneval, "n_uneval")) return false;
        if (!eq_int(g.ci_active, e.ci_active, "ci_active")) return false;
        const auto& gc = g.certificates;
        const auto& ec = e.certificates;
        if (!eq_int(gc.n_uneval_zero, ec.n_uneval_zero, "cert.n_uneval_zero") ||
            !eq_int(gc.mep_force_ok, ec.mep_force_ok, "cert.mep_force_ok") ||
            !eq_int(gc.ci_force_ok, ec.ci_force_ok, "cert.ci_force_ok") ||
            !eq_int(gc.true_saddle_energy, ec.true_saddle_energy,
                    "cert.true_saddle_energy") ||
            !eq_int(gc.ci_adjacent_perp, ec.ci_adjacent_perp,
                    "cert.ci_adjacent_perp") ||
            !eq_int(gc.force_tolerance, ec.force_tolerance,
                    "cert.force_tolerance") ||
            !eq_int(gc.certified_ci_only_branch, ec.certified_ci_only_branch,
                    "cert.certified_ci_only_branch") ||
            !eq_int(gc.certified_full_band_branch,
                    ec.certified_full_band_branch,
                    "cert.certified_full_band_branch") ||
            !eq_int(gc.certified_hook_branch, ec.certified_hook_branch,
                    "cert.certified_hook_branch")) {
            return false;
        }
        if (!eq_int(static_cast<long long>(g.theta.size()),
                    static_cast<long long>(e.theta.size()), "theta_n"))
            return false;
        // Continuous fields: tolerant.
        if (!close(g.barrier_estimate, e.barrier_estimate, "barrier_estimate",
                   i))
            return false;
        if (!close(g.max_oracle_force, e.max_oracle_force, "max_oracle_force",
                   i))
            return false;
        for (std::size_t k = 0; k < g.theta.size(); ++k) {
            if (!close(g.theta[k], e.theta[k], "theta", i)) return false;
        }
    }
    return true;
}

}  // namespace neb
}  // namespace gpr
