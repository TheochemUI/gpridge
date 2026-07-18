// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Unified-schema (params.capnp) NEB loader. Kept in its own translation unit
// so it includes ONLY the namespaced gpr::schema header; the legacy dimer
// loader (CapnProtoManager.cpp) includes the global-namespace
// gprd_params.capnp header, and the two roots both spell `InputParameters`.
// Separate TUs keep the symbols from colliding.

#include "CapnProtoManager.h"
#include "gpr/neb/AcquisitionStrategy.h"
#include "gpr/neb/GPNEB.h"
#include "schema/params.capnp.h"

namespace gpr::io {

namespace {

gpr::neb::AcquisitionType mapAcquisition(gpr::schema::AcquisitionType a)
{
    using S = gpr::schema::AcquisitionType;
    using T = gpr::neb::AcquisitionType;
    switch (a) {
        case S::MAX_VARIANCE:
            return T::MaxVariance;
        case S::MAX_FORCE:
            return T::MaxForce;
        case S::UCB:
            return T::UCB;
        case S::THOMPSON_SAMPLING:
            return T::ThompsonSampling;
        case S::IMSPE:
            return T::IMSPE;
        case S::EXPECTED_IMPROVEMENT:
            return T::ExpectedImprovement;
        case S::PRIORITY_CASCADE:
            return T::PriorityCascade;
        case S::TPE:
            return T::TPE;
        case S::PSBAX:
            return T::PSBAX;
    }
    // Unreachable for a valid message; capnp enums round-trip exhaustively.
    return T::IMSPE;
}

gpr::neb::NEBMode mapMode(gpr::schema::NebMode m)
{
    using S = gpr::schema::NebMode;
    using T = gpr::neb::NEBMode;
    switch (m) {
        case S::STANDARD:
            return T::Standard;
        case S::AIE:
            return T::AIE;
        case S::OIE:
            return T::OIE;
        case S::GP_AIE:
            return T::GP_AIE;
        case S::GP_OIE:
            return T::GP_OIE;
    }
    return T::GP_OIE;
}

}  // namespace

void loadNebConfigFromCapnp(const std::string& binary_filename,
                            gpr::neb::GPNEBConfig& config)
{
    int fd = open(binary_filename.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Error: Could not open file: " +
                                 binary_filename);
    }
    struct stat file_stats;
    if (fstat(fd, &file_stats) < 0) {
        close(fd);
        throw std::runtime_error("Error: Could not get file stats for: " +
                                 binary_filename);
    }
    off_t size = file_stats.st_size;
    if (size == 0) {
        close(fd);
        throw std::runtime_error("Error: Input file is empty: " +
                                 binary_filename);
    }
    const void* mapped_ptr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapped_ptr == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("Error: Could not mmap file: " +
                                 binary_filename);
    }

    kj::ArrayPtr<const capnp::word> wordPtr(
        reinterpret_cast<const capnp::word*>(mapped_ptr),
        size / sizeof(capnp::word));
    capnp::FlatArrayMessageReader reader(wordPtr);
    auto params = reader.getRoot<gpr::schema::InputParameters>();

    auto method = params.getMethod();
    if (!method.hasNeb()) {
        munmap(const_cast<void*>(mapped_ptr), size);
        close(fd);
        throw std::runtime_error(
            "Error: capnp config carries no NebParams (method union is not "
            "neb): " +
            binary_filename);
    }

    auto neb = method.getNeb();

    // --- NEB driver knobs (NebParams) ------------------------------------
    config.mode = mapMode(neb.getMode());
    config.acquisition = mapAcquisition(neb.getAcquisition());
    config.conv_tol = neb.getConvergedForce();
    config.max_outer_iter = neb.getMaxIterations();
    config.max_inner_iter_gp = neb.getMaxInnerIter();
    config.spring_constant = neb.getSpringConstant();
    config.spring_constant_min = neb.getSpringConstantMin();
    config.use_geometric_spring = neb.getGeometricSpring();
    config.climbing_image = neb.getClimbingImage();
    config.climbing_image_converged_only = neb.getClimbingImageConvergedOnly();
    config.ci_activation_tol = neb.getCiActivationTol();
    config.ci_activation_factor = neb.getCiActivationFactor();
    config.use_idpp = neb.getIdpp();
    config.use_sidpp = neb.getSidpp();
    config.sidpp_alpha = neb.getSidppAlpha();
    config.sidpp_geodesic = neb.getSidppGeodesic();
    config.use_geodesic_image_prior = neb.getGeodesicImagePrior();
    config.use_three_phase_picker = neb.getThreePhasePicker();
    config.seed_full_chain = neb.getSeedFullChain();
    config.evals_per_iter = neb.getOieEvals();
    config.per_image_min_train = neb.getPerImageMinTrain();
    config.per_image_knn = neb.getPerImageKnn();
    config.imspe_refit_skip_relative_tol = neb.getImspeRefitSkipRelativeTol();
    config.theta_shift_skip_tol = neb.getThetaShiftSkipTol();
    config.theta_shift_skip_auto = neb.getThetaShiftSkipAuto();
    config.gp_warm_start_max_iter = neb.getGpWarmStartMaxIter();
    config.scalefree_trust = neb.getScalefreeTrust();
    config.scalefree_tau = neb.getScalefreeTau();

    // --- Shared GP conditioning blocks -----------------------------------
    // Principled nugget lives in HsSvd (kernel-factorization conditioning);
    // the length-scale prior in the hyperparameter-optimizer block.
    auto hssvd = params.getHsSvd();
    config.use_hssvd_solver = hssvd.getUseSolver();
    config.principled_nugget = hssvd.getPrincipledNugget();
    config.kappa_max = hssvd.getKappaMax();
    config.use_ls_prior =
        params.getOptimizer().getLengthScalePriors().getLengthScalePrior();

    munmap(const_cast<void*>(mapped_ptr), size);
    close(fd);
}

}  // namespace gpr::io
