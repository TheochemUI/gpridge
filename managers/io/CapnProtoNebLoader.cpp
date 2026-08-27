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
#include "gpr/neb/OCINEBController.h"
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

DistanceMetricType mapDistanceMetric(gpr::schema::DistanceMetric m)
{
    using S = gpr::schema::DistanceMetric;
    switch (m) {
        case S::MAX1_D_LOG:
            return DistanceMetricType::MAX_1D_LOG;
        case S::RMSD:
            return DistanceMetricType::RMSD;
        case S::EMD:
            return DistanceMetricType::EMD;
    }
    return DistanceMetricType::EMD;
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
    config.reparam_period = neb.getReparamPeriod();
    config.reparam_tol = neb.getReparamTol();
    config.eon_inner_mode = neb.getEonInnerMode();

    // --- L-BFGS inner-relaxation block (NebLbfgs) -------------------------
    auto lbfgs = neb.getLbfgs();
    config.lbfgs_max_move = lbfgs.getMaxMove();
    config.lbfgs_memory = lbfgs.getMemory();
    config.lbfgs_inverse_curvature = lbfgs.getInverseCurvature();
    config.lbfgs_finite_difference = lbfgs.getFiniteDifference();
    config.lbfgs_auto_scale = lbfgs.getAutoScale();
    config.lbfgs_angle_reset = lbfgs.getAngleReset();
    config.lbfgs_distance_reset = lbfgs.getDistanceReset();
    config.lbfgs_sketch_history = lbfgs.getSketchHistory();
    config.lbfgs_sketch_seed = lbfgs.getSketchSeed();
    config.lbfgs_sketch_h0_rank = lbfgs.getSketchH0Rank();
    config.lbfgs_sketch_h0_eps = lbfgs.getSketchH0Eps();

    // --- Trust-region / certifier block (NebTrust) ------------------------
    auto trust = neb.getTrust();
    config.trust_metric = mapDistanceMetric(trust.getMetric());
    config.use_adaptive_trust = trust.getUseAdaptive();
    config.trust_radius = trust.getRadius();
    config.trust_adaptive_A = trust.getAdaptiveA();
    config.trust_adaptive_floor = trust.getAdaptiveFloor();
    config.trust_t_min = trust.getTMin();
    config.trust_delta_explore = trust.getDeltaExplore();
    config.trust_half_life = trust.getHalfLife();
    config.trust_ratio_at_limit = trust.getRatioAtLimit();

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

void loadOciMmfConfigFromCapnp(const std::string& binary_filename,
                               gpr::neb::OCINEBConfig& oci_config)
{
    // RAII so every throw path unmaps and closes.
    struct Mapped {
        const void* ptr = nullptr;
        off_t size = 0;
        int fd = -1;
        ~Mapped()
        {
            if (ptr != nullptr) munmap(const_cast<void*>(ptr), size);
            if (fd >= 0) close(fd);
        }
    } m;
    m.fd = open(binary_filename.c_str(), O_RDONLY);
    if (m.fd < 0) {
        throw std::runtime_error("Error: Could not open file: " +
                                 binary_filename);
    }
    struct stat file_stats;
    if (fstat(m.fd, &file_stats) < 0 || file_stats.st_size == 0) {
        throw std::runtime_error("Error: Could not read config file: " +
                                 binary_filename);
    }
    m.size = file_stats.st_size;
    m.ptr = mmap(nullptr, m.size, PROT_READ, MAP_SHARED, m.fd, 0);
    if (m.ptr == MAP_FAILED) {
        m.ptr = nullptr;
        throw std::runtime_error("Error: Could not mmap file: " +
                                 binary_filename);
    }

    kj::ArrayPtr<const capnp::word> wordPtr(
        reinterpret_cast<const capnp::word*>(m.ptr),
        m.size / sizeof(capnp::word));
    capnp::FlatArrayMessageReader reader(wordPtr);
    auto params = reader.getRoot<gpr::schema::InputParameters>();
    auto method = params.getMethod();
    if (!method.hasNeb()) {
        throw std::runtime_error(
            "Error: capnp config carries no NebParams (method union is not "
            "neb): " +
            binary_filename);
    }

    auto mmf = method.getNeb().getMmf();
    oci_config.use_mmf = mmf.getUseMmf();
    oci_config.dest_minmode_dimer = mmf.getDestMinmodeDimer();
    oci_config.trigger_force = mmf.getTriggerForce();
    oci_config.trigger_factor = mmf.getTriggerFactor();
    oci_config.max_steps = mmf.getMaxSteps();
    oci_config.alignment_cos_tol = mmf.getAngleTol();
    oci_config.dimer_max_phases = mmf.getMaxPhases();
    oci_config.dimer_max_inner_iter = mmf.getMaxInnerIter();
    oci_config.dimer_max_rot_iter = mmf.getMaxRotIter();
    oci_config.dimer_eval_image1 = mmf.getEvalImage1();
    oci_config.perturb_along_tangent = mmf.getPerturb();
    oci_config.keep_force_improving_burst = mmf.getKeepImproving();
    oci_config.dimer_imspe_soft_threshold = mmf.getImspeSoftThreshold();
}

}  // namespace gpr::io
