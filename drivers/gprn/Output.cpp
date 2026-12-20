// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdio>
#include <cstdlib>

#include "drivers/gprn/Gprn.h"

namespace gprn::driver {

namespace {

// JSON number, or null when the value is not finite. %.17g would emit
// the bare tokens nan/inf, which are not JSON.
const char* formatJsonNumber(double value, char* buf, std::size_t buf_size)
{
    if (!std::isfinite(value)) return "null";
    const int wrote = std::snprintf(buf, buf_size, "%.17g", value);
    if (wrote <= 0 || static_cast<std::size_t>(wrote) >= buf_size)
        return "null";
    return buf;
}

}  // namespace

// ---- Run summary and HDF5 writers ---------------------------------------

// The scalars of a finished run, in the order and under the names the
// /summary group and the neb_summary frame metadata use.
std::vector<std::pair<std::string, double>> bandSummaryScalars(
    const gpr::neb::GPNEBResult& result,
    const gpr::neb::OCINEBOracleCallSummary& oracle_summary)
{
    return {
        {"barrier_eV", result.barrier_energy},
        {"barrier_reverse_eV", result.reverse_barrier_energy},
        {"n_outer_iter", static_cast<double>(oracle_summary.outer_iterations)},
        {"oracle_calls", static_cast<double>(oracle_summary.total)},
        {"oracle_calls_to_convergence",
         static_cast<double>(oracle_summary.to_convergence)},
        {"oracle_calls_endpoints",
         static_cast<double>(oracle_summary.endpoints)},
        {"oracle_calls_initial", static_cast<double>(oracle_summary.initial)},
        {"oracle_calls_outer", static_cast<double>(oracle_summary.outer)},
        {"oracle_calls_validation",
         static_cast<double>(oracle_summary.validation)},
        {"gp_hyperparameter_refits",
         static_cast<double>(oracle_summary.hyperparameter_refits)},
        {"gp_fixed_theta_refreshes",
         static_cast<double>(oracle_summary.fixed_theta_refreshes)},
        {"converged", result.converged ? 1.0 : 0.0},
        {"convergence_status",
         static_cast<double>(static_cast<int>(result.convergence_status))},
        {"max_energy_image", static_cast<double>(result.max_energy_image)},
    };
}

const char* convergenceStatusName(gpr::neb::GPNEBConvergenceStatus status)
{
    switch (status) {
        case gpr::neb::GPNEBConvergenceStatus::ForceTolerance:
            return "force_tolerance";
        case gpr::neb::GPNEBConvergenceStatus::ModelNoiseFloor:
            return "model_noise_floor";
        case gpr::neb::GPNEBConvergenceStatus::NotConverged:
            break;
    }
    return "not_converged";
}

// The run summary as one JSON object, written into the first band frame's
// metadata (key neb_summary) so readcon readers of the .con and its corpus
// see it. Integer counts are written as integers; a non-finite barrier is
// null.
std::string bandSummaryJson(
    const gpr::neb::GPNEBResult& result,
    const gpr::neb::OCINEBOracleCallSummary& oracle_summary)
{
    std::ostringstream json;
    json << "{\"schema\": \"gprn-neb-summary/1\"";
    for (const auto& [name, value]:
         bandSummaryScalars(result, oracle_summary)) {
        json << ", \"" << name << "\": ";
        if (name == "converged") {
            json << (value != 0.0 ? "true" : "false");
        } else if (!std::isfinite(value)) {
            json << "null";
        } else if (name.rfind("barrier", 0) == 0) {
            char number[32];
            std::snprintf(number, sizeof number, "%.17g", value);
            json << number;
        } else {
            json << static_cast<long long>(value);
        }
    }
    json << ", \"convergence_status_name\": \""
         << convergenceStatusName(result.convergence_status)
         << "\", \"units\": {\"energy\": \"eV\"}}";
    return json.str();
}

#ifdef WITH_HDF5
void dumpBandTrace(gpr::io::H5Dumper& dump, const gpr::neb::GPNEBResult& result)
{
    // The band state mixes measured and surrogate rows. A separate global
    // posterior snapshot carries its own exact geometries, means and variances.
    if (!result.band_trace.empty()) {
        const double n_trace = static_cast<double>(result.band_trace.size());
        dump.dump("/trace/n_records", &n_trace, 1);
        for (const auto& rec: result.band_trace) {
            const std::string base = "/trace/" + std::to_string(rec.outer);
            const double outer_d = static_cast<double>(rec.outer);
            dump.dump(base + "/outer", &outer_d, 1);
            if (rec.oracle_calls >= 0) {
                const double calls = static_cast<double>(rec.oracle_calls);
                dump.dump(base + "/oracle_calls", &calls, 1);
            }
            if (!rec.energies.empty())
                dump.dump(base + "/energies", rec.energies.data(),
                          rec.energies.size());
            if (!rec.posterior_energy_variance.empty())
                dump.dump(base + "/posterior_energy_variance",
                          rec.posterior_energy_variance.data(),
                          rec.posterior_energy_variance.size());
            if (!rec.neb_force_norm.empty())
                dump.dump(base + "/neb_force_norm", rec.neb_force_norm.data(),
                          rec.neb_force_norm.size());
            if (!rec.measured.empty())
                dump.dump(base + "/measured", rec.measured.data(),
                          rec.measured.size());
            const auto& mean = rec.global_posterior_mean;
            const auto& variance = rec.global_posterior_variance;
            if (mean.R.rows() > 0) {
                const double images = mean.R.rows();
                const double dof = mean.R.cols();
                dump.dump(base + "/global_gp/n_images", &images, 1);
                dump.dump(base + "/global_gp/dof", &dof, 1);
                const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                    Eigen::RowMajor>
                    positions = mean.R,
                    gradients = mean.G;
                dump.dump(base + "/global_gp/positions", positions.data(),
                          positions.size());
                dump.dump(base + "/global_gp/energies", mean.E.data(),
                          mean.E.size());
                dump.dump(base + "/global_gp/gradients", gradients.data(),
                          gradients.size());
                std::vector<double> energy_variance(mean.R.rows());
                Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
                    gradient_variance(mean.R.rows(), mean.R.cols());
                for (Eigen::Index i = 0; i < mean.R.rows(); ++i) {
                    const auto joint =
                        gpr::neb::detail::jointObservationVariance(variance, i);
                    energy_variance[i] = joint.energy;
                    gradient_variance.row(i) = joint.gradient.transpose();
                }
                dump.dump(base + "/global_gp/energy_variance",
                          energy_variance.data(), energy_variance.size());
                dump.dump(base + "/global_gp/gradient_variance",
                          gradient_variance.data(), gradient_variance.size());
            }
            dump.dump(base + "/magn_sigma2", &rec.magn_sigma2, 1);
            dump.dump(base + "/sigma2_noise", &rec.sigma2_noise, 1);
            if (!rec.length_scales.empty())
                dump.dump(base + "/length_scales", rec.length_scales.data(),
                          rec.length_scales.size());
        }
    }
}

// Place band coordinates (moving atoms only, or every atom) into a
// whole-structure vector. Fixed atoms take \p fill (reactant coordinates
// for positions, zeros for gradients).
Eigen::VectorXd expandToAllAtoms(const FullAtomLayout& layout,
                                 const Eigen::VectorXd& band,
                                 const Eigen::VectorXd& fill)
{
    const auto n_all = static_cast<Eigen::Index>(layout.atomic_numbers.size());
    const Eigen::Index n3 = 3 * n_all;
    auto unknown = [n3]() {
        Eigen::VectorXd bad = Eigen::VectorXd::Zero(n3);
        for (Eigen::Index k = 0; k < bad.size(); ++k)
            bad(k) = std::numeric_limits<double>::quiet_NaN();
        return bad;
    };
    if (band.size() == n3) return band;
    const auto n_moving = static_cast<Eigen::Index>(layout.moving_index.size());
    if (n_moving <= 0 || fill.size() != n3 || band.size() != 3 * n_moving)
        return unknown();
    Eigen::VectorXd out = fill;
    for (Eigen::Index k = 0; k < n_moving; ++k) {
        const auto index = static_cast<Eigen::Index>(
            layout.moving_index[static_cast<std::size_t>(k)]);
        if (index < 0 || index >= n_all) return unknown();
        out.segment<3>(3 * index) = band.segment<3>(3 * k);
    }
    return out;
}

// Cumulative image distance and the force on the improved tangent
// (Henkelman and Jonsson 2000), zero at the endpoints, for /path.
void bandPathCoordinates(const Eigen::MatrixXd& images,
                         const Eigen::MatrixXd& forces,
                         const Eigen::VectorXd& energies,
                         Eigen::VectorXd& rxn_coord, Eigen::VectorXd& f_para)
{
    const Eigen::Index n = images.rows();
    rxn_coord = Eigen::VectorXd::Zero(n);
    f_para = Eigen::VectorXd::Zero(n);
    for (Eigen::Index i = 1; i < n; ++i)
        rxn_coord(i) =
            rxn_coord(i - 1) + (images.row(i) - images.row(i - 1)).norm();
    if (forces.rows() != n || forces.cols() != images.cols() ||
        energies.size() != n) {
        for (Eigen::Index i = 1; i + 1 < n; ++i)
            f_para(i) = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    for (Eigen::Index i = 1; i + 1 < n; ++i) {
        const Eigen::VectorXd plus =
            (images.row(i + 1) - images.row(i)).transpose();
        const Eigen::VectorXd minus =
            (images.row(i) - images.row(i - 1)).transpose();
        const double e_prev = energies(i - 1), e = energies(i),
                     e_next = energies(i + 1);
        if (!std::isfinite(e_prev) || !std::isfinite(e) ||
            !std::isfinite(e_next) || !plus.allFinite() || !minus.allFinite()) {
            f_para(i) = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        bool finite_force = true;
        for (Eigen::Index c = 0; c < forces.cols(); ++c) {
            if (!std::isfinite(forces(i, c))) finite_force = false;
        }
        if (!finite_force) {
            f_para(i) = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        Eigen::VectorXd tau;
        if (e_next > e && e > e_prev) {
            tau = plus;
        } else if (e_next < e && e < e_prev) {
            tau = minus;
        } else {
            const double up = std::abs(e_next - e), down = std::abs(e - e_prev);
            const double hi = std::max(up, down), lo = std::min(up, down);
            tau = e_next > e_prev ? Eigen::VectorXd(plus * hi + minus * lo)
                                  : Eigen::VectorXd(plus * lo + minus * hi);
        }
        const double norm = tau.norm();
        if (norm > 0.0) f_para(i) = forces.row(i).transpose().dot(tau) / norm;
    }
}

// band.h5 unless --gp-trace false: the GP state that is not a set of
// frames. The band, its summary and the observations are in the readcon
// files.
void writeGpTraceH5(const std::string& path,
                    const gpr::neb::GPNEBResult& result)
{
    gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
    // /2: the global_gp group of each record is optional (present with
    // --trace-band-history), and each record carries oracle_calls.
    dump.rootAttribute("schema", "gprn-gp-trace/2");
    dumpBandTrace(dump, result);
}

// --full-h5: the whole band in the shared NEB band layout (schema
// neb-band/1): /path as ChemGP wrote it, /metadata with atomic numbers and
// cell, 2-D /training, /summary and /trace. Rows are whole structures.
void writeFullBandH5(const std::string& path,
                     const gpr::neb::GPNEBResult& result,
                     const gpr::neb::OCINEBOracleCallSummary& oracle_summary,
                     const gpr::Observation* training,
                     const FullAtomLayout& layout)
{
    gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
    dump.rootAttribute("schema", "neb-band/1");
    const auto n_all = static_cast<Eigen::Index>(layout.atomic_numbers.size());
    const Eigen::VectorXd zeros = Eigen::VectorXd::Zero(3 * n_all);
    using RowMatrix =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    if (result.path) {
        const int n = result.path->numImages();
        RowMatrix images(n, 3 * n_all), gradients(n, 3 * n_all);
        Eigen::VectorXd energies(n);
        bool all_gradients = true;
        for (int i = 0; i < n; ++i) {
            const auto& im = result.path->image(i);
            images.row(i) =
                expandToAllAtoms(layout, im.positions, layout.positions)
                    .transpose();
            energies(i) = im.energy;
            if (im.gradient.size() == im.positions.size())
                gradients.row(i) =
                    expandToAllAtoms(layout, im.gradient, zeros).transpose();
            else
                all_gradients = false;
        }
        Eigen::VectorXd rxn_coord, f_para;
        const Eigen::MatrixXd forces =
            all_gradients ? Eigen::MatrixXd(-gradients) : Eigen::MatrixXd();
        bandPathCoordinates(images, forces, energies, rxn_coord, f_para);
        dump.dump2d("/path/images", images.data(), n, 3 * n_all);
        dump.dump("/path/energies", energies.data(), n);
        if (all_gradients)
            dump.dump2d("/path/gradients", gradients.data(), n, 3 * n_all);
        dump.dump("/path/f_para", f_para.data(), n);
        dump.dump("/path/rxn_coord", rxn_coord.data(), n);
    }

    std::vector<std::int32_t> numbers(layout.atomic_numbers.begin(),
                                      layout.atomic_numbers.end());
    dump.dumpInt32("/metadata/atomic_numbers", numbers.data(), numbers.size());
    if (layout.has_cell)
        dump.dump("/metadata/cell", layout.box.data(), layout.box.size());
    const std::int32_t converged = result.converged ? 1 : 0;
    const std::int32_t oracle_calls = oracle_summary.total;
    const std::int32_t max_image = result.max_energy_image;
    dump.dumpInt32("/metadata/converged", &converged, 1);
    dump.dumpInt32("/metadata/oracle_calls", &oracle_calls, 1);
    dump.dumpInt32("/metadata/max_energy_image", &max_image, 1);

    if (training && training->R.rows() > 0 && training->R.cols() > 0 &&
        training->G.rows() == training->R.rows() &&
        training->G.cols() == training->R.cols()) {
        const Eigen::Index rows = training->R.rows();
        RowMatrix R(rows, 3 * n_all), G(rows, 3 * n_all);
        Eigen::VectorXd E(rows);
        for (Eigen::Index i = 0; i < rows; ++i) {
            R.row(i) = expandToAllAtoms(layout, training->R.row(i).transpose(),
                                        layout.positions)
                           .transpose();
            G.row(i) =
                expandToAllAtoms(layout, training->G.row(i).transpose(), zeros)
                    .transpose();
            E(i) = (training->E.rows() == 1 && training->E.cols() > i)
                       ? training->E(0, i)
                       : (training->E.rows() > i && training->E.cols() > 0
                              ? training->E(i, 0)
                              : std::numeric_limits<double>::quiet_NaN());
        }
        dump.dump2d("/training/positions", R.data(), rows, 3 * n_all);
        dump.dump2d("/training/gradients", G.data(), rows, 3 * n_all);
        dump.dump("/training/energies", E.data(), rows);
    }

    for (const auto& [name, value]: bandSummaryScalars(result, oracle_summary))
        dump.dump("/summary/" + name, &value, 1);
    dumpBandTrace(dump, result);
}

#endif

namespace {

// IUPAC symbols indexed by atomic number (Z = 1..103); index 0 unused.
constexpr const char* kElementSymbols[] = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na",
    "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",
    "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag",
    "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr",
    "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
    "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am",
    "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"};

}  // namespace

// Scatter a packed band vector onto the reactant frame. moving_index is
// the file index of each packed coordinate. A vector that already holds
// one coordinate per template atom is copied as-is. fill supplies atoms
// the band does not carry (reactant coordinates, or null for zeros).
bool expandBandVector(std::size_t n_atoms, const std::vector<int>& moving_index,
                      const double* values, Eigen::Index n_values,
                      const double* fill, std::vector<double>& out)
{
    if (n_values < 0) {
        out.clear();
        return false;
    }
    const auto full = static_cast<Eigen::Index>(3 * n_atoms);
    out.assign(3 * n_atoms, 0.0);
    if (fill != nullptr) {
        for (std::size_t k = 0; k < out.size(); ++k)
            out[k] = fill[k];
    }
    if (n_values == full) {
        if (n_values > 0 && values == nullptr) {
            out.clear();
            return false;
        }
        for (Eigen::Index k = 0; k < n_values; ++k)
            out[static_cast<std::size_t>(k)] = values[k];
        return true;
    }
    if (!moving_index.empty() &&
        n_values == static_cast<Eigen::Index>(3 * moving_index.size())) {
        if (values == nullptr) {
            out.clear();
            return false;
        }
        for (std::size_t k = 0; k < moving_index.size(); ++k) {
            const int index = moving_index[k];
            if (index < 0 || static_cast<std::size_t>(index) >= n_atoms) {
                out.clear();
                return false;
            }
            const std::size_t dst = 3 * static_cast<std::size_t>(index);
            const std::size_t src = 3 * k;
            out[dst] = values[src];
            out[dst + 1] = values[src + 1];
            out[dst + 2] = values[src + 2];
        }
        return true;
    }
    out.clear();
    return false;
}

// Forces (minus the flat gradient) onto the template atom count. A
// moving-only gradient is written on moving_index and every other atom
// gets a zero force. The CON forces section holds forces, as the observation
// archive does.
bool placeImageForces(const Eigen::VectorXd& gradient,
                      const readcon::CFrame& tmpl,
                      const std::vector<int>& moving_index,
                      std::vector<double>& out)
{
    if (!expandBandVector(tmpl.num_atoms, moving_index, gradient.data(),
                          gradient.size(), nullptr, out)) {
        out.clear();
        return false;
    }
    for (double& component: out)
        component = -component;
    return gradient.allFinite();
}

#ifdef USE_READCON_DB
// The .con stays the file the campaign reads. The corpus is the same
// frames, queryable by composition, beside that file.
std::unique_ptr<readcon_db::Corpus> openTraceCorpus(const char* con_path)
{
    try {
        const auto dir = std::filesystem::path(con_path).string() + ".corpus";
        std::filesystem::create_directories(dir);
        return std::make_unique<readcon_db::Corpus>(dir.c_str());
    } catch (const std::exception& error) {
        std::cerr << "trace corpus skipped: " << error.what() << "\n";
        return nullptr;
    }
}

void appendTraceFrame(readcon_db::Corpus* corpus, std::uint64_t traj,
                      readcon::RKRConFrame* frame, const char* source)
{
    if (!corpus || !frame) return;
    // Serialize the frame via libreadcon_core and ingest the UTF-8 CON text
    // directly into libreadcon_db (C ABI 1.4) so the corpus records the
    // logical `source` label ("band" / "band-trace") without any temporary
    // staging file or cross-cdylib frame-handle cast.
    const readcon::RKRConFrame* frames[] = {frame};
    char* con_text = nullptr;
    std::uintptr_t con_len = 0;
    int st = RKRDB_ERR;
    if (readcon::rkr_write_frames_to_string(frames, 1, &con_text, &con_len) ==
            readcon::RKR_STATUS_SUCCESS &&
        con_text != nullptr) {
        std::uint32_t count = 0;
        st = rkrdb_extend_trajectory_str(corpus->id(), traj, con_text, source,
                                         &count);
    }
    readcon::rkr_free_string(con_text);
    if (st != RKRDB_OK) std::cerr << "trace corpus extend skipped\n";
}

#endif

// Multi-frame readcon spec-v3 path writer: one frame per image, cell +
// per-atom metadata cloned from the reactant .con, per-frame JSON
// metadata line carrying energy / neb_band / neb_bead so downstream
// readcon consumers (the bench aggregation, chemparseplot) recover the
// band profile without touching the HDF5.
void writePathCon(const char* path, const gpr::neb::GPNEBResult& result,
                  const char* reactant_path,
                  const std::vector<std::vector<uint64_t>>& image_ids,
                  const std::vector<int>& moving_index,
                  const std::string& summary_json)
{
    if (!result.path || path == nullptr) return;

    readcon::RKRConFrame* tmpl_frame =
        readcon::rkr_read_first_frame(reactant_path);
    if (!tmpl_frame) {
        std::cerr << "write-con: could not re-read " << reactant_path << "\n";
        return;
    }
    readcon::CFrame* tmpl = readcon::rkr_frame_to_c_frame(tmpl_frame);
    if (!tmpl) {
        readcon::free_rkr_frame(tmpl_frame);
        std::cerr << "write-con: could not parse " << reactant_path << "\n";
        return;
    }

    readcon::RKRConFrameWriter* writer =
        readcon::create_writer_from_path_c(path);
    if (!writer) {
        readcon::free_c_frame(tmpl);
        readcon::free_rkr_frame(tmpl_frame);
        std::cerr << "write-con: could not open " << path << "\n";
        return;
    }
#ifdef USE_READCON_DB
    auto corpus = openTraceCorpus(path);
#endif

    const double cell[3] = {tmpl->cell[0], tmpl->cell[1], tmpl->cell[2]};
    const double angles[3] = {tmpl->angles[0], tmpl->angles[1],
                              tmpl->angles[2]};
    char* raw_meta = readcon::rkr_frame_metadata_json(tmpl_frame);
    const std::string tmpl_meta =
        raw_meta == nullptr ? std::string() : std::string(raw_meta);
    readcon::rkr_free_string(raw_meta);
    const std::string lattice_member = latticeVectorsJsonMember(
        tmpl_meta.empty() ? nullptr : tmpl_meta.c_str());
    const int n_images = result.path->numImages();
    const auto n_atoms = tmpl->num_atoms;
    std::vector<double> reactant_xyz(3 * n_atoms);
    for (std::size_t a = 0; a < n_atoms; ++a) {
        reactant_xyz[3 * a + 0] = tmpl->atoms[a].x;
        reactant_xyz[3 * a + 1] = tmpl->atoms[a].y;
        reactant_xyz[3 * a + 2] = tmpl->atoms[a].z;
    }

    bool ok = true;
    for (int i = 0; i < n_images && ok; ++i) {
        const auto& im = result.path->image(i);
        std::vector<double> expanded;
        if (!expandBandVector(n_atoms, moving_index, im.positions.data(),
                              im.positions.size(), reactant_xyz.data(),
                              expanded)) {
            std::cerr << "write-con: image " << i << " has "
                      << im.positions.size() / 3 << " atoms, template has "
                      << n_atoms << "\n";
            ok = false;
            break;
        }
        const double* placed = expanded.data();
        // The writer regenerates the JSON line from builder metadata and
        // emits the spec-v3 units object itself; the header-line argument
        // is ignored, so the energy goes in through the metadata call.
        std::vector<double> forces;
        const bool have_forces =
            placeImageForces(im.gradient, *tmpl, moving_index, forces);
        const double fmax =
            have_forces ? gpr::io::maxAtomicForce(forces.data(), n_atoms)
                        : std::numeric_limits<double>::quiet_NaN();
        const char* role = "intermediate";
        if (i == 0)
            role = "reactant";
        else if (i + 1 == n_images)
            role = "product";
        else if (im.is_climbing)
            role = "climbing";
        char energy_json[64];
        char head[256];
        std::snprintf(
            head, sizeof head,
            "{\"energy\": %s, \"neb_band\": 0, \"neb_bead\": %d, "
            "\"role\": \"%s\"",
            formatJsonNumber(im.energy, energy_json, sizeof energy_json), i,
            role);
        // The run summary rides on the first frame, so readers of the .con
        // and of its corpus see it without the HDF5 file.
        const std::string meta_text =
            std::string(head) +
            (i == 0 && !summary_json.empty()
                 ? ", \"neb_summary\": " + summary_json
                 : std::string()) +
            lattice_member + "}";
        const char* meta = meta_text.c_str();
        readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
            cell, angles, "Generated by gprn", meta, "", "");
        if (!builder) {
            ok = false;
            break;
        }
        (void)readcon::rkr_frame_builder_set_metadata_json(builder, meta);
        (void)readcon::rkr_frame_builder_set_energy(builder, im.energy);
        (void)readcon::rkr_frame_builder_set_neb_band(builder, 0);
        (void)readcon::rkr_frame_builder_set_neb_bead(
            builder, static_cast<std::uint64_t>(i));
        (void)readcon::rkr_frame_builder_set_string_metadata(builder, "role",
                                                             role);
        if (have_forces && std::isfinite(fmax))
            (void)readcon::rkr_frame_builder_set_scalar_metadata(builder,
                                                                 "fmax", fmax);
        // Tracked spec-v3 atom ids: image_ids carries the original
        // per-atom identity through the endpoint assignment and any
        // mid-run realignment, so the written file restores the
        // user's original ordering/identity exactly. Falls back to
        // the template's ids when no tracked row exists.
        const std::vector<uint64_t>* ids_row =
            (static_cast<int>(image_ids.size()) == n_images &&
             image_ids[static_cast<size_t>(i)].size() == n_atoms)
                ? &image_ids[static_cast<size_t>(i)]
                : nullptr;
        for (std::size_t a = 0; a < n_atoms && ok; ++a) {
            const auto& atom = tmpl->atoms[a];
            const auto z = atom.atomic_number;
            const char* symbol =
                (z >= 1 && z <= 103) ? kElementSymbols[z] : "X";
            const uint64_t atom_id = ids_row ? (*ids_row)[a] : atom.atom_id;
            const double* force = have_forces ? forces.data() + 3 * a : nullptr;
            if (gpr::io::addAtomWithOptionalForce(
                    builder, symbol, placed[3 * a], placed[3 * a + 1],
                    placed[3 * a + 2], atom.is_fixed, atom_id, atom.mass,
                    force) != 0) {
                ok = false;
            }
        }
        if (!ok) {
            readcon::free_rkr_frame_builder(builder);
            break;
        }
        readcon::RKRConFrame* frame =
            readcon::rkr_frame_builder_build(&builder);
        if (!frame) {
            ok = false;
            break;
        }
        const readcon::RKRConFrame* frames[] = {frame};
        if (readcon::rkr_writer_extend(writer, frames, 1) != 0) ok = false;
#ifdef USE_READCON_DB
        appendTraceFrame(corpus.get(), 1, frame, "band");
#endif
        readcon::free_rkr_frame(frame);
    }
#ifdef USE_READCON_DB
    if (ok && corpus && !summary_json.empty()) {
        if (rkrdb_set_trajectory_metadata(corpus->id(), 1,
                                          summary_json.c_str()) != RKRDB_OK) {
            std::cerr << "trace corpus trajectory metadata skipped\n";
        }
    }
#endif
    if (!ok) std::cerr << "write-con: failed writing " << path << "\n";

    readcon::free_rkr_writer(writer);
    readcon::free_c_frame(tmpl);
    readcon::free_rkr_frame(tmpl_frame);
}

// Multi-frame spec-v3 writer for the per-outer band history. Emits one frame
// per (outer, image) carrying a JSON header with the outer index, the band
// position (neb_bead), the predicted energy, the per-image posterior ENERGY
// variance, and the NEB force norm, so the variance-collapse diagnosis can be
// reconstructed and visualized from the con trace alone. Requires the run to
// have recorded geometries (config.record_band_trace_geometry).
void writeTraceCon(const char* path, const gpr::neb::GPNEBResult& result,
                   const char* reactant_path,
                   const std::vector<int>& moving_index)
{
    if (path == nullptr || result.band_trace.empty()) return;

    readcon::RKRConFrame* tmpl_frame =
        readcon::rkr_read_first_frame(reactant_path);
    if (!tmpl_frame) {
        std::cerr << "trace-con: could not re-read " << reactant_path << "\n";
        return;
    }
    readcon::CFrame* tmpl = readcon::rkr_frame_to_c_frame(tmpl_frame);
    if (!tmpl) {
        readcon::free_rkr_frame(tmpl_frame);
        std::cerr << "trace-con: could not parse " << reactant_path << "\n";
        return;
    }
    readcon::RKRConFrameWriter* writer =
        readcon::create_writer_from_path_c(path);
    if (!writer) {
        readcon::free_c_frame(tmpl);
        readcon::free_rkr_frame(tmpl_frame);
        std::cerr << "trace-con: could not open " << path << "\n";
        return;
    }
#ifdef USE_READCON_DB
    auto corpus = openTraceCorpus(path);
#endif

    const double cell[3] = {tmpl->cell[0], tmpl->cell[1], tmpl->cell[2]};
    const double angles[3] = {tmpl->angles[0], tmpl->angles[1],
                              tmpl->angles[2]};
    char* raw_meta = readcon::rkr_frame_metadata_json(tmpl_frame);
    const std::string tmpl_meta =
        raw_meta == nullptr ? std::string() : std::string(raw_meta);
    readcon::rkr_free_string(raw_meta);
    const std::string lattice_member = latticeVectorsJsonMember(
        tmpl_meta.empty() ? nullptr : tmpl_meta.c_str());
    const auto n_atoms = tmpl->num_atoms;
    std::vector<double> reactant_xyz(3 * n_atoms);
    for (std::size_t a = 0; a < n_atoms; ++a) {
        reactant_xyz[3 * a + 0] = tmpl->atoms[a].x;
        reactant_xyz[3 * a + 1] = tmpl->atoms[a].y;
        reactant_xyz[3 * a + 2] = tmpl->atoms[a].z;
    }

    bool ok = true;
    for (const auto& rec: result.band_trace) {
        const int n_images = static_cast<int>(rec.positions.size());
        for (int i = 0; i < n_images && ok; ++i) {
            const auto& pos = rec.positions[static_cast<size_t>(i)];
            std::vector<double> placed;
            if (!expandBandVector(n_atoms, moving_index, pos.data(),
                                  static_cast<Eigen::Index>(pos.size()),
                                  reactant_xyz.data(), placed)) {
                std::cerr << "trace-con: image " << i << " has "
                          << pos.size() / 3 << " atoms, template has "
                          << n_atoms << "\n";
                ok = false;
                break;
            }
            const double missing = std::numeric_limits<double>::quiet_NaN();
            const double energy = i < static_cast<int>(rec.energies.size())
                                      ? rec.energies[i]
                                      : missing;
            const double var =
                i < static_cast<int>(rec.posterior_energy_variance.size())
                    ? rec.posterior_energy_variance[i]
                    : missing;
            const double fnorm = i < static_cast<int>(rec.neb_force_norm.size())
                                     ? rec.neb_force_norm[i]
                                     : missing;
            Eigen::VectorXd gradient;
            if (i < static_cast<int>(rec.gradients.size())) {
                const auto& stored = rec.gradients[static_cast<std::size_t>(i)];
                gradient = Eigen::Map<const Eigen::VectorXd>(
                    stored.data(), static_cast<Eigen::Index>(stored.size()));
            }
            std::vector<double> forces;
            const bool have_forces =
                placeImageForces(gradient, *tmpl, moving_index, forces);
            const double fmax =
                have_forces ? gpr::io::maxAtomicForce(forces.data(), n_atoms)
                            : std::numeric_limits<double>::quiet_NaN();
            char energy_json[64];
            char var_json[64];
            char fnorm_json[64];
            char head[320];
            std::snprintf(
                head, sizeof head,
                "{\"energy\": %s, "
                "\"neb_band\": %d, \"neb_bead\": %d, "
                "\"role\": \"trace\", "
                "\"posterior_energy_variance\": %s, "
                "\"neb_force_norm\": %s",
                formatJsonNumber(energy, energy_json, sizeof energy_json),
                rec.outer, i, formatJsonNumber(var, var_json, sizeof var_json),
                formatJsonNumber(fnorm, fnorm_json, sizeof fnorm_json));
            const std::string meta = std::string(head) + lattice_member + "}";
            readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
                cell, angles, "Generated by gprn (band trace)", meta.c_str(),
                "", "");
            if (!builder) {
                ok = false;
                break;
            }
            (void)readcon::rkr_frame_builder_set_metadata_json(builder,
                                                               meta.c_str());
            (void)readcon::rkr_frame_builder_set_energy(builder, energy);
            (void)readcon::rkr_frame_builder_set_neb_band(
                builder, static_cast<std::uint64_t>(rec.outer));
            (void)readcon::rkr_frame_builder_set_neb_bead(
                builder, static_cast<std::uint64_t>(i));
            (void)readcon::rkr_frame_builder_set_string_metadata(
                builder, "role", "trace");
            if (have_forces && std::isfinite(fmax))
                (void)readcon::rkr_frame_builder_set_scalar_metadata(
                    builder, "fmax", fmax);
            for (std::size_t a = 0; a < n_atoms && ok; ++a) {
                const auto& atom = tmpl->atoms[a];
                const auto z = atom.atomic_number;
                const char* symbol =
                    (z >= 1 && z <= 103) ? kElementSymbols[z] : "X";
                const double* force =
                    have_forces ? forces.data() + 3 * a : nullptr;
                if (gpr::io::addAtomWithOptionalForce(
                        builder, symbol, placed[3 * a], placed[3 * a + 1],
                        placed[3 * a + 2], atom.is_fixed, atom.atom_id,
                        atom.mass, force) != 0) {
                    ok = false;
                }
            }
            if (!ok) {
                readcon::free_rkr_frame_builder(builder);
                break;
            }
            readcon::RKRConFrame* frame =
                readcon::rkr_frame_builder_build(&builder);
            if (!frame) {
                ok = false;
                break;
            }
            const readcon::RKRConFrame* frames[] = {frame};
            if (readcon::rkr_writer_extend(writer, frames, 1) != 0) ok = false;
#ifdef USE_READCON_DB
            appendTraceFrame(corpus.get(), 1, frame, "band-trace");
#endif
            readcon::free_rkr_frame(frame);
        }
    }
    if (!ok) std::cerr << "trace-con: failed writing " << path << "\n";

    readcon::free_rkr_writer(writer);
    readcon::free_c_frame(tmpl);
    readcon::free_rkr_frame(tmpl_frame);
}

}  // namespace gprn::driver
