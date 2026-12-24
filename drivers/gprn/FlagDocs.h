// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The table that gprn --help prints: one row per flag, in group order.
// scripts/gen_cli_reference.py reads it to build docs/cli_reference.md.

#ifndef GPRIDGE_DRIVERS_GPRN_FLAGDOCS_H
#define GPRIDGE_DRIVERS_GPRN_FLAGDOCS_H

namespace gprn::driver {

// ---- --help: grouped flag listing ------------------------------------
//
// All GP-related options present as ONE coherent "GP model" section:
// every --gp-* flag plus the GP-adjacent knobs that pick the acquisition
// function, the uncertainty/hyperparameter modes, the trust metric, and
// the training-chain seeding policy. Every other flag is grouped per
// docs/cli_reference.md. This table is the source of truth for the generated
// reference; keep descriptions tied to code or to a recorded external source.
struct FlagDoc {
    const char* group;
    const char* spec;
    const char* desc;
};

constexpr FlagDoc kFlagDocs[] = {
    // -- NEB core --------------------------------------------------
    {"NEB core", "--reactant <r.con>",
     "Reactant endpoint geometry (required)."},
    {"NEB core", "--product <p.con>", "Product endpoint geometry (required)."},
    {"NEB core", "--config <run.toml|params.bin>",
     "TOML supplies defaults overridden by explicit CLI options. Binary Cap'n "
     "Proto overrides NEB/MMF controls; run paths and GP selections stay on "
     "the CLI. Requires use_capnp=true."},
    {"NEB core", "--nimages N",
     "Number of intermediate NEB images (excluding endpoints). "
     "Default 8 (builds 10 images: 8 interior + 2 endpoints)."},
    {"NEB core", "--nebmode <mode>",
     "One of standard, oie, aie, gp_aie, gp_oie, gp_local. Default gp_oie. "
     "gp_local relaxes the band on a pair-additive spline baseline of the "
     "whole system plus a Cartesian GP residual over the atoms that carry "
     "the endpoint motion, and measures the worst image each round "
     "(--gp-local-batch sets how many). Unknown values exit with an error."},
    {"NEB core", "--climbing-image <bool>",
     "Enable the climbing-image variant. Default true."},
    {"NEB core", "--climbing-image-converged-only <bool>",
     "Once the climbing image is active, test convergence on its NEB force "
     "alone, as eOn does. False requires the maximum NEB force over the "
     "whole band to meet the tolerance. Default true."},
    {"NEB core", "--ci-activation-tol <eV/A>",
     "Absolute force tolerance that arms CI activation (eOn ci_after). "
     "Default 0.5."},
    {"NEB core", "--ci-activation-factor <f>",
     "Relative force factor that arms CI activation (eOn ci_after_rel). "
     "Default 0.8."},
    {"NEB core", "--converged-force <eV/A>",
     "Force convergence criterion for the whole band. Default 0.05."},
    {"NEB core", "--convergence-force-norm <norm>",
     "Force norm: auto, l2, linf or max_force_on_atom. Default auto keeps "
     "the atomic saddle and Euclidean whole-band criteria."},
    {"NEB core", "--max-iterations N",
     "Maximum outer NEB iterations; 0 builds the initial band without "
     "relaxation and exits 0. Default 200."},
    {"NEB core", "--spring-constant <k_max>",
     "NEB spring constant ceiling. Default 5.0 (eOn)."},
    {"NEB core", "--spring-constant-min <k_min>",
     "Spring constant floor for the variable-spring taper; negative "
     "derives 0.1*k_max. Default -1."},
    {"NEB core", "--neb-max-inner-iter N",
     "Cap on inner GP relaxation steps per outer iteration; nonpositive "
     "uses condition-driven relaxation. Default 0."},
    {"NEB core", "--neb-reparam-period N",
     "Reparameterization period (compatibility knob). Default 0."},
    {"NEB core", "--neb-reparam-tol <tol>",
     "Reparameterization tolerance (compatibility knob). Default -1."},
    {"NEB core", "--neb-eon-inner-mode <bool>",
     "Use the eOn-style inner relaxation loop. Default false."},
    {"NEB core", "--geometric-spring <bool>",
     "Use geometric (arc-length aware) spring forces instead of the "
     "plain NEB spring. Default false."},
    {"NEB core", "--uncertainty-aware-projection <bool>",
     "UA-NEB: remove the tangent component of the band force in the "
     "surrogate's Sigma^-1 force-variance metric instead of the "
     "Euclidean one. Default false."},
    {"NEB core", "--kernel-support-freezes-band <bool>",
     "Stop the whole band when any image is outside kernel support. "
     "Default true. False holds the blocked image and keeps relaxing the "
     "images still inside support; the band still stops when every interior "
     "image is blocked."},
    {"NEB core", "--oie-fixed-point-measured-step <bool>",
     "OIE fixed-point iteration uses the measured step rather than the "
     "predicted one. Default true."},
    {"NEB core", "--oie-fixed-point-reparam <bool>",
     "Reparameterize inside the OIE fixed-point loop. Default true."},
    {"NEB core", "--oie-hook-reparam <bool>",
     "Reparameterize at the OIE hook point. Default true."},
    // -- Path initialization ----------------------------------------
    {"Path initialization", "--idpp <bool>",
     "Seed the initial band with image-dependent pair potential (IDPP) "
     "relaxation. Default false, which leaves the linear interpolation. "
     "With --idpp true and no --sidpp, the sequential variant is used."},
    {"Path initialization", "--sidpp <bool>",
     "Sequential IDPP seeding (eOn default). --sidpp true selects it on "
     "its own; --sidpp false with --idpp true selects classic IDPP."},
    {"Path initialization", "--sidpp-alpha <a>",
     "SIDPP step-size parameter. Default 0.33."},
    {"Path initialization", "--sidpp-geodesic <bool>",
     "Use inverse-distance geodesic interpolation for SIDPP instead of "
     "Cartesian. true selects geodesic SIDPP on its own. Default false."},
    {"Path initialization", "--geodesic-retraction <bool>",
     "With a geodesic path, retract every band step in the image's "
     "internal coordinates (true) or take the Cartesian step (false). "
     "Default false."},
    {"Path initialization", "--neb-hold-refined-spacing <bool>",
     "A refined band attempt holds the chord-leak equidistribution spacing "
     "through spring rest lengths; false relaxes the resampled band under "
     "the plain springs. Default true."},
    {"Path initialization", "--relative-neighborhood-graph <bool>",
     "Build the shared internal-coordinate set from Toussaint RNG "
     "graphs instead of Gabriel graphs. Default false."},
    {"Path initialization", "--gp-geodesic-image-prior <bool>",
     "Add the soft geodesic heat-kernel prior term to image placement. "
     "Default false."},
    {"Path initialization", "--endpoint-assign <bool>",
     "Align the product onto the reactant frame via Kabsch+Hungarian "
     "before interpolation, only when the match preserves atom "
     "identity. Default true."},
    {"Path initialization", "--endpoint-assign-kmax <k>",
     "libira km_factor used only by --midrun-realign. Default 1.8."},
    {"Path initialization", "--midrun-realign <bool>",
     "IRA-align each image onto its predecessor at the reparam cadence; "
     "GP-transparent. Default false."},
    {"Path initialization", "--seed <N>", "RNG seed. Default 42."},
    {"Runtime", "--linalg-threads <N>",
     "Dense linear-algebra threads (Eigen, OpenBLAS, OpenMP). Default 1."},
    {"Runtime", "--linalg-mode <reproducible|library>",
     "Distributed factorization: reproducible runs the tile-ordered kernels "
     "(same bits at every rank and thread count), library calls the "
     "ScaLAPACK/SLATE routines. The HS-SVD kernel eigensolve runs Eigen's "
     "self-adjoint solver on the host in both modes. Library mode uses "
     "cuSOLVER at one rank when a GPU is present, and ScaLAPACK pdsyev from "
     "order 1 across ranks when unconstrained reductions are enabled. "
     "In-process Eigen and BLAS products remain single-threaded in both "
     "modes. Default reproducible."},
    {"Runtime", "--oracle-batch-chunk <K>",
     "Oracle points per batch chunk shared out over the MPI ranks: 0 "
     "evaluates every point a rank owns in one call, K cuts a step into "
     "contiguous chunks of K. Default 0."},
    {"Runtime", "--kernel-threads <N>",
     "Independent kernel-block threads per MPI rank. Requires linalg-threads "
     "1. Default 1."},
    {"Runtime", "--environment-gpu-library <PATH>",
     "stdpar GPU library for environment GP fitting and prediction."},
    {"Runtime", "--training-product-library <PATH|scheme2:ENGINE>",
     "Scheme II product for training matrices: a GPU library path, or "
     "scheme2:fp64 / scheme2:int8 for the CPU engines (options :moduli=N "
     ":bits=B :provider=mkl|onednn|builtin :library=PATH). With --linalg-mode "
     "reproducible the distributed tile factorization and solves take their "
     "products from the CPU engine."},
    // -- L-BFGS inner relaxation --------------------------------------
    {"Trust / certificates", "--ci-index-certificate <bool>",
     "Additional true-PES first-order-saddle certificate on the converged "
     "climbing image. Measure the lowest curvatures and leave a higher-index "
     "stationary point along its offending mode. Default false."},
    {"Trust / certificates", "--force-stop-certificate <bool>",
     "Certify the stopped climbing image: once its true force is under "
     "tolerance, measure one Cartesian stencil, accept a first-order saddle "
     "and leave a higher-order point along its extra negative mode. With "
     "false the search returns at the force stop and the index is a separate "
     "validation. Default false; --oracle-stencil implies true."},
    {"Trust / certificates", "--vibrational-stencil <full|vibrational>",
     "Coordinates a true-oracle Hessian stencil displaces. full (default) "
     "measures every Cartesian coordinate, and the resolution includes the "
     "rigid columns. vibrational displaces only the vibrational directions "
     "and can call a borderline mode resolved where full calls it unresolved. "
     "TOML: [band] vibrational_stencil."},
    {"Trust / certificates", "--band-midpoint-certificate <bool>",
     "Additional path-resolution certificate: relax segment midpoints and "
     "measure suspected ridges above the climbing image. Default false."},
    {"Trust / certificates", "--band-leak-bound <bool>",
     "Require the measured chord-discretization leak to meet the force "
     "tolerance. Default false."},
    {"Trust / certificates", "--irc-certificate <bool>",
     "Walk both ways from the converged saddle and compare the ends with "
     "the reactant and the product. Default on. Off prints "
     "ball=skipped graph=skipped and does not run the walk."},
    {"Trust / certificates", "--irc-saddle-hessian <measured|model>",
     "Saddle step of the IRC certificate. measured (default) builds the "
     "Cartesian central-difference Hessian; on a cell whose search did not "
     "store that stencil it reports the vibrational index, including "
     "first_order. model uses the fitted mean Hessian for the direction, "
     "keeps it only when the true force says it is downhill, and labels "
     "the index as not measured. TOML: [band] irc_saddle_hessian."},
    {"L-BFGS inner relaxation", "--neb-band-engine <kind>",
     "Inner-band stepper: rg-lbfgs (production default), rg-fire "
     "(rgmin FIRE2), rg-saddle "
     "(rgsaddle BandSession on the linked library, ABI minor 71), "
     "rg-saddle-rtr (rgsaddle Riemannian trust region RTR-tCG on the "
     "band, same linked library), rg-saddle-ode12r (rgsaddle ODE12r "
     "adaptive Euler on "
     "the band force, one band evaluation per trial), "
     "rg-saddle-ode12r-exp (ODE12r with the per-image exponential "
     "metric), or internal-lbfgs (parity harness)."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-max-move <A>",
     "Unweighted per-atom Cartesian cap in Angstrom, not a mass-weighted "
     "Matter displacement. Default 0.1."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-memory N",
     "L-BFGS history length. Default 20."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-inverse-curvature <c>",
     "Initial inverse-curvature scale. Default 0.01."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-finite-difference <eps>",
     "Finite-difference step for curvature estimation. Default 1e-6."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-auto-scale <bool>",
     "Auto-scale the initial Hessian approximation. Default true."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-angle-reset <bool>",
     "Reset history on a large angle change between successive "
     "directions. Default true."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-distance-reset <bool>",
     "Reset history on a large step-distance change. Default true."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-sketch-history N",
     "Sketched-Hessian history size; 0 uses standard L-BFGS. Default 0."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-sketch-seed <N>",
     "RNG seed for the sketched Hessian. Default 1."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-sketch-h0-rank N",
     "Sketched H0 rank; 0 uses a scalar H0. Default 0."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-sketch-h0-eps <eps>",
     "Sketched H0 regularization. Default 1e-3."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-newton-agreement <eV/A>",
     "Force residual above which a 1/kappa step undershoots the Newton "
     "step and the configured band trust is kept. Default 2.0."},
    // -- OCINEB / MMF burst -------------------------------------------
    {"OCINEB / MMF burst", "--use-mmf <bool>",
     "Enable the OCINEB dimer-burst controller on the CI image. Default "
     "false."},
    {"OCINEB / MMF burst", "--mmf-handoff-policy <policy>",
     "Dimer handoff: auto, adaptive, or gp-band-fallback. Adaptive follows "
     "the force and posterior certificates; gp-band-fallback also requires "
     "a trap or information exhaustion for the first refinement. Default "
     "auto selects gp-band-fallback for GP bands and adaptive otherwise."},
    {"OCINEB / MMF burst", "--rg-minmode-dimer <bool>",
     "RgMinMode Dimer (Jónsson/Heyden) for the climbing-image burst. "
     "Default false keeps AtomicDimer."},
    {"OCINEB / MMF burst", "--mmf-trigger-force <eV/A>",
     "Force threshold that triggers a burst; 0 disables the trigger. "
     "Default 0."},
    {"OCINEB / MMF burst", "--mmf-trigger-factor <f>",
     "Relative trigger factor (lambda_rel). Default 0.31."},
    {"OCINEB / MMF burst", "--mmf-max-steps N",
     "Max dimer steps per burst; 0 uses condition-driven stopping. "
     "Default 0."},
    {"OCINEB / MMF burst", "--mmf-angle-tol <cos>",
     "Alignment cosine tolerance for the dimer rotation. Default 0.85."},
    {"OCINEB / MMF burst", "--mmf-max-phases N",
     "Max burst phases; 0 uses condition-driven stopping. Default 0."},
    {"OCINEB / MMF burst", "--mmf-max-inner-iter N",
     "Max dimer inner iterations per phase. Default 0."},
    {"OCINEB / MMF burst", "--dimer-kappa-beta LENGTH",
     "Basin constrained dimer switching length; 0 disables, paper uses 5 A"},
    {"OCINEB / MMF burst", "--mmf-max-rot-iter N",
     "Max dimer rotation iterations. Default 10."},
    {"OCINEB / MMF burst", "--mmf-eval-image1 <bool>",
     "Evaluate image 1 during the burst. Default true."},
    {"OCINEB / MMF burst", "--mmf-perturb <A>",
     "Perturbation distance along the dimer mode. Default 0.05."},
    {"OCINEB / MMF burst", "--mmf-keep-improving <bool>",
     "Keep a partial burst result when force still drops instead of "
     "discarding it. Default true."},
    {"OCINEB / MMF burst", "--mmf-imspe-soft-threshold <t>",
     "Soft IMSPE threshold gating the burst. Default 0."},
    // -- Acquisition / OIE ---------------------------------------------
    {"Acquisition / OIE", "--three-phase-picker <bool>",
     "Use the three-phase acquisition picker. Default true."},
    {"Acquisition / OIE", "--no-three-phase-picker",
     "Force --three-phase-picker off without taking a value."},
    {"Acquisition / OIE", "--restricted-variance-acquisition <bool>",
     "Oracle an interior image whose proposed-position energy variance "
     "exceeds the fitted likelihood noise s^2. Default false."},
    {"Acquisition / OIE", "--oie-evals N",
     "Oracle evaluations requested per OIE iteration. Default 1."},
    {"Acquisition / OIE", "--use-psis-laplace <bool>",
     "Use Pareto-smoothed importance sampling for the Laplace "
     "posterior. Default false."},
    {"Acquisition / OIE", "--use-psis-deterministic <bool>",
     "Use deterministic PSIS resampling. Default true."},
    {"Acquisition / OIE", "--use-delta-method <bool>",
     "Use the delta-method correction for the Laplace posterior. "
     "Default false."},
    {"Acquisition / OIE", "--rff-features N",
     "Random Fourier Features count; 0 disables the RFF model; auto "
     "selects the count by held-out validation against the exact GP. "
     "Default 0."},
    {"Acquisition / OIE", "--rff-force-tol-fraction <fraction>",
     "Fraction of the 0.0514221 eV/A force tolerance allowed as "
     "random-feature force error. 0 derives it from the gradient noise "
     "so the error cannot move a converged decision. Default 0."},
    {"GP model", "--gp-local-tier <bool>",
     "Run the per-image local tier under the classic joint profiles: each "
     "interior image predicts from its own model of its k nearest rows, and "
     "the global model is promoted to a prior-mean-aware random-feature "
     "regulariser once every interior image is local, so the exact global "
     "model stops growing with the training set. Default false."},
    // -- GP model (unified: every --gp-* flag plus the GP-adjacent
    //    acquisition / uncertainty / hyperparameter / trust / seeding
    //    knobs, so the GP configuration story reads as one section) ---
    {"GP model", "--acquisition <name>",
     "One of ucb, imspe, ei, max_variance, max_force, thompson, "
     "priorityCascade "
     "(or priority_cascade), tpe, psbax. Default tpe. Unknown values "
     "exit with an error."},
    {"GP model", "--predict-sum <compensated|scheme1|scheme2|kernel_float>",
     "Predict product. compensated sums each TwoProductFMA expansion and "
     "rounds once, and is the default. scheme1 is Ozaki Scheme I, scheme2 is "
     "Ozaki Scheme II, and kernel_float is the Scheme II product formed with "
     "kernel_float vectors."},
    {"GP model", "--gp-variance-convention <latent|predictive>",
     "Reported posterior variance: latent (nugget-free, every backend agrees) "
     "or "
     "predictive (classic get_variance.m, nugget included). Default latent."},
    {"GP model", "--stable-posterior-variance",
     "Use cancellation-free posterior variances and the local spectral floor. "
     "TOML key uncertainty.stable_posterior_variance. Default false."},
    {"GP model", "--uncertainty-mode <mode>",
     "One of map, laplace, laplace-slice (or laplace_slice), eb, svgd, "
     "bma. Default map when unset. Unknown non-null values exit with an "
     "error."},
    {"GP model", "--hyperparameter-mode <mode>",
     "One of map_lbfgs (or lbfgs, bb), scg, inla. Also accepts "
     "rgmin_scg and rgmin:<method>, where method is "
     "one of lbfgs bfgs sr1 sr2 steepest adam bb fire fire2 dogleg or "
     "an NLCG rule. When the flag is omitted, classic profiles default "
     "to scg and every other profile defaults to rgmin:lbfgs."},
    {"GP model", "--rgsaddle-library <TEXT>",
     "Selects the index test on the linked librgsaddle (ABI minor 71). "
     "A non-empty value is the selection and turns the test on. "
     "RgsaddleClient::load checks the ABI stamp of that linked library. "
     "When the selection is set, the converged saddle is tested for "
     "index 1 by a lowest-mode session on the true surface and the "
     "curvature is reported. An omitted flag leaves the test off. "
     "RGSADDLE_LIBRARY fills the same selection when the flag is "
     "omitted."},
    {"GP model", "--index-test <kind>",
     "Lowest-mode kind for the rgsaddle index test: lanczos or dimer. "
     "dimer is RgMinMode Jónsson/Heyden plane rotation. Default "
     "lanczos."},
    {"GP model", "--rgsaddle-refine <bool>",
     "After the band converges, refine its maximum with a partitioned "
     "rational function optimisation on the true surface (rgsaddle "
     "SellaSaddle, order 1). Runs when the index test is selected. "
     "Its oracle cost "
     "is reported apart from the search. Default false."},
    {"GP model", "--sella-min <bool>",
     "After the index test, settle with rgsaddle SellaMin on the true "
     "surface. Runs when the index test is selected. Default false."},
    {"GP model", "--hyperparameter-objective <mode>",
     "One of loo (or loocv, loo_cv), local-loo (or local_loo), nlml. "
     "Default nlml when unset."},
    {"GP model", "--trust-metric <metric>",
     "One of max1dlog (or max_1d_log), rmsd, emd. Default emd (Earth "
     "Mover's Distance, the production certificate)."},
    {"GP model", "--seed-full-chain <bool>",
     "Seed GP training data from the full initial chain rather than "
     "only the endpoints. Default false."},
    {"GP model", "--secant-hessian-method <bfgs|sr1|bofill>",
     "True-gradient secant update for the band relaxation, the climbing "
     "image and a climbing-image dimer. Default bofill. BFGS is "
     "rgmin_bfgs_hessian_update. The library refuses a pair when y.s or "
     "|s^T B s| is at most the absolute 1e-12 floor (code 9, "
     "RGMIN_HESSIAN_CURVATURE_REFUSED), and that refusal does not move "
     "the reference. A repeated relation can still be accepted "
     "when a pair is already stored, the residual is inside the relative "
     "resolution, and y.s is positive, without calling the library. SR1 "
     "is rgmin_sr1_hessian_update and refuses when |d.s| is at most "
     "1e-12 or below 1e-8 |d| |s| (code 9, "
     "RGMIN_HESSIAN_CURVATURE_REFUSED). Bofill is Powell symmetric "
     "Broyden plus the "
     "symmetric rank-one term through rgsaddle_hessian_bofill and uses "
     "the linked librgsaddle. The summary always prints the secant "
     "counters."},
    {"GP model", "--secant-hessian-consistency <bool>",
     "Compare the band GP's Hessian action with the true-force secant and "
     "buy one force probe on mismatch. Default false."},
    {"GP model", "--secant-quadratic-mean <bool>",
     "Use the secant quadratic as the band GP mean, added to a ZBL or Morse "
     "prior when that prior is on. With more than one intermediate image, "
     "gpNEB turns this mean off and prints \"[secant-quadratic] mean disabled "
     "across band images; consistency and curvature seeds remain enabled\"; "
     "consistency checks and curvature seeds stay as requested. One "
     "intermediate image keeps the requested mean. Default false."},
    {"GP model", "--secant-seed-curvature <bool>",
     "Seed the inner-relaxation scale, the climbing direction and dimer or "
     "P-RFO curvature from true-force secants. Saddle seeds reject bfgs, "
     "which retains only positive curvature and can erase the negative mode. "
     "Default false."},
    {"GP model", "--secant-consistency-tolerance <fraction>",
     "Relative directional mismatch threshold. Default 0.25."},
    {"GP model", "--secant-fd-step <angstrom>",
     "One-sided true-force HVP displacement. Default 0.001."},
    {"GP model", "--no-seed-full-chain",
     "Force --seed-full-chain off without taking a value."},
    {"GP model", "--gp-model-profile <profile>",
     "One of chemgp (or chem_gp, CHEMGP), gprd_zbl (or gprd-zbl, "
     "GPRD_ZBL, zbl), or extended (or EXTENDED). Unknown values exit "
     "with an error. Default extended."},
    {"GP model", "--gp-zbl-prior-mean <bool>",
     "Use the switched ZBL residual prior mean. Default false."},
    {"GP model", "--gp-ff-prior-mean <bool>",
     "Use a Morse force-field prior mean for the GP. Default false."},
    {"GP model", "--gp-prior-mean-potential <NAME[:PARAMETERS]>",
     "rgpot potential used as the residual prior mean. Empty selects "
     "none, which is the default. NAME is an rgpot backend and "
     "PARAMETERS are key=value pairs the backend reads."},
    {"GP model", "--gp-population-prior <file>",
     "Population prior table of log length scales per element pair."},
    {"GP model", "--gp-reactive-types <bool>",
     "Give atoms whose covalent bond set differs between reactant and "
     "product their own reactive atom type, so reactive pairs learn their "
     "own length scales. Default true."},
    {"GP model", "--gp-learn-noise <bool>",
     "Learn the likelihood noise as a hyperparameter (NLML objective "
     "only). Default false."},
    {"GP model", "--gp-output-scale-floor <bool>",
     "Floor the output standardization scale at the energy the gradient "
     "data imply, so a near-flat energy target does not amplify the "
     "standardized gradients. Raises a collapsing scale only. Default "
     "false."},
    {"GP model", "--gp-no-output-norm <bool>",
     "Disable output (energy/force target) normalization. Default "
     "false."},
    {"GP model", "--gp-rigid-null-deflation <bool>",
     "Deflate per-geometry rigid-motion nullspace modes from the free-system "
     "kernel before factorization. Incompatible with --principled-nugget true "
     "(pass --principled-nugget false) and rejected on ScaLAPACK builds. "
     "Default false."},
    {"GP model", "--gp-virtual-obs <bool>",
     "Enable conditioning-only virtual observations at internal-trust "
     "clip points. Default false."},
    {"GP model", "--gp-virtual-obs-noise <sigma>",
     "Heteroscedastic noise tag for virtual observations. Default 0.04."},
    {"GP model", "--gp-drift-budget <bool>",
     "Anchored cumulative drift budget in the inner loop; false leaves "
     "the kernel-support bound and per-step certifier as the only "
     "inner trust gates. Default true."},
    {"GP model", "--gp-channel-survey <bool>",
     "Post-convergence surrogate-only survey for competing reaction "
     "channels, reported as [channel-survey] lines. Default false."},
    {"GP model", "--gp-geodesic-prior <bool>",
     "Soft geodesic heat prior over the live band; amplitude "
     "evidence-fitted at each refit, zero optimum falls back to the "
     "atomistic kernel exactly. Default false."},
    {"GP model", "--gp-adaptive-prune <bool>",
     "Drop training observations whose exact block downdate moves neither "
     "the band energy nor a Cartesian force by one likelihood sigma. "
     "Default true."},
    {"GP model", "--gp-observation-archive <off|auto|dir>",
     "Persist every oracle evaluation in a readcon-db corpus. auto "
     "derives a directory beside --output. Default auto. Requires a "
     "readcon-db build; without it gprn exits 2 unless this is off."},
    {"GP model", "--gp-init <file>",
     "Load a trained GP from this gp-state.npz before the search. Its "
     "observations are prior data and are not counted as oracle calls."},
    {"GP model", "--restart <dir>",
     "Load gp-state.npz from a previous gprn directory, or the "
     "gp-state.npz beside a previous output file, and continue from "
     "that GP."},
    {"GP model", "--gp-adaptive-prune-growth <n>",
     "Training-set growth between adaptive-prune passes. Default 5."},
    {"GP model", "--gp-variance-spread-factor <x>",
     "Treat the band posterior as resolved only when its worst image is "
     "within x times its typical image, alongside the absolute variance "
     "bar. The absolute bar is fixed while design density is not, so a "
     "longer band starts denser, has smaller variance everywhere, and clears "
     "the same bar without having learned more. Default 0 disables "
     "the test and keeps the absolute bar alone."},
    {"GP model", "--gp-outer-budget-per-image <bool>",
     "Read --max-iterations as a budget per image rather than per run. The "
     "acquisition oracles about one image per outer iteration, so a band of "
     "n images needs n outers to be covered once; read absolutely the same "
     "number gives a longer band less chance per image, and a setting tuned "
     "at one image count is silently wrong at another. Default false, which "
     "keeps the absolute reading every recorded board was run under."},
    {"GP model", "--gp-refit-cadence <n>",
     "Training-set appends between full hyperparameter refits. The refit "
     "is cubic in the kernel order, so raising this trades hyperparameter "
     "freshness for wall time without dropping any observation. Default 5."},
    {"GP model", "--gp-resolution-dedup <bool>",
     "Admit an acquisition as a training row only when it is farther from "
     "every existing row than the model can resolve, "
     "d = l sqrt(noise/signal)/2, where signal is the physical signal "
     "variance. "
     "The dimer path already bounds itself this way. Costs no information: "
     "every acquisition reaches the observation archive before this decision "
     "and per-image models re-select archived rows, so what is bounded is the "
     "active set the factorisation runs on. Default true."},
    {"GP model", "--gp-endpoint-symmetry <bool>",
     "Train on the symmetry image of every oracle row for a degenerate "
     "rearrangement, whose product is the reactant with like atoms "
     "relabelled and rigidly moved. IRA finds the relabelling; the run "
     "refuses to start when it maps either endpoint farther than "
     "--trust-radius from the other, or when the frame has fixed atoms or "
     "a periodic cell (pass --gp-nonperiodic true for a cluster in a .con "
     "box). Only the OIE and AIE modes accept it. The image row "
     "is exact for a potential invariant under relabelling and rigid "
     "(including improper) motion. Default false."},
    {"GP model", "--gp-adaptive-prune-max <n>",
     "Hard ceiling on training observations, enforced at prune points by "
     "dropping least-influential rows until the count is under it. Default "
     "0, which leaves the set unbounded. The publication command passes "
     "128. The kernel order is this count times (1 + 3 natoms). Rows within "
     "one kernel length of the live band are kept."},
    {"GP model", "--gp-chem-hyper <bool>",
     "Chemistry-constrained factorized hyperparameter refits: pairtype "
     "lengthscale ratios from descriptor spreads, global scale + noise "
     "+ prefactor per refit on a few eigendecompositions. Default "
     "false."},
    {"GP model", "--gp-hssvd <bool>",
     "Use the HS-SVD stable-basis solver. Default true."},
    {"GP model", "--gp-nonperiodic <bool>",
     "Use an isolated molecular GP and band independently of the CON vacuum "
     "box. Exclude molecular rigid rotations in dimer searches. Default "
     "false."},
    {"GP model", "--gp-seed-con-forces <bool>",
     "Seed training from a finite energy and a complete force section "
     "already stored in the input CON. Default false: the oracle evaluates "
     "that geometry, which is what a geometry-only CON does."},
    {"GP model", "--molecular-rigid-motion <bool>",
     "Remove whole-molecule translation and rotation from the tangents, "
     "spring lengths, forces and trial steps of an isolated, fully free "
     "molecular band. Default false."},
    {"GP model", "--gp-frozen-activation-distance <angstrom>",
     "Radius around the moving atoms within which frozen atoms enter the "
     "kernel. Zero keeps the loader default of 5 A."},
    {"GP model", "--gp-local-fraction <f>",
     "gp_local: atoms whose endpoint displacement reaches f times the "
     "largest endpoint displacement carry the path motion and form the "
     "local subspace of the Cartesian GP. Default 0.1."},
    {"GP model", "--gp-local-radius <angstrom>",
     "gp_local: moving atoms within this distance of a selected atom join "
     "the polished set. Default 0 (displacement selection only)."},
    {"GP model", "--gp-local-window <N>",
     "gp_local: retained observations in the local model. Default 16."},
    {"GP model", "--gp-local-trust <angstrom>",
     "gp_local: largest polish displacement per image from the stepped "
     "band, adapted by the measured energy error. Default 0.3."},
    {"GP model", "--gp-local-inner-max <N>",
     "gp_local: quasi-Newton iterations per polish. Default 20."},
    {"GP model", "--gp-local-refit-iters <N>",
     "gp_local: marginal-likelihood iterations of the seed fit; 0 keeps the "
     "data-spacing seed. Default 0."},
    {"GP model", "--gp-local-refit-every <N>",
     "gp_local: rebuild the residual model on the refitted baseline, with "
     "the substrate Hessian, every N outer iterations. Default 4."},
    {"GP model", "--gp-local-noise <sigma>",
     "gp_local: standard deviation of the energy and gradient channels of "
     "the local model. Default 1e-3."},
    {"GP model", "--gp-local-pair-cutoff <angstrom>",
     "gp_local: cutoff of the pair-additive spline baseline fitted to every "
     "measured force; the substrate relaxes on its Hessian. 0 disables it. "
     "Default 9.5."},
    {"GP model", "--gp-local-pair-spacing <angstrom>",
     "gp_local: knot spacing of the baseline radial function in Angstrom. "
     "Default 0 derives it from the force tolerance (0.05 at 0.01 eV/A)."},
    {"GP model", "--gp-local-cycles <N>",
     "gp_local: substrate-step and local-polish cycles per outer iteration. "
     "Default 2."},
    {"GP model", "--gp-local-pair-split <angstrom>",
     "gp_local: baseline pairs beyond this distance are summed once per "
     "round and held as a linear model through its band steps; 0 sums every "
     "pair on every step. Default 7."},
    {"GP model", "--gp-local-pair-tail-refresh <angstrom>",
     "gp_local: atom displacement that also resums the baseline tail inside "
     "a round; 0 resums only at round starts. Default 0."},
    {"GP model", "--gp-local-far-trust <angstrom>",
     "gp_local: trust radius of one substrate step in the far subspace. "
     "Default 0.5."},
    {"GP model", "--gp-local-far-refresh <angstrom>",
     "gp_local: image displacement that refreshes its substrate Hessian. "
     "Default 0.05."},
    {"GP model", "--gp-local-initial-sweep <bool>",
     "gp_local: measure every interior image of the seeded band before the "
     "first relaxation. Default true."},
    {"GP model", "--gp-local-inner-tol <factor>",
     "gp_local: surrogate band force at which a relaxation round stops, as a "
     "fraction of the convergence force. Default 0.5."},
    {"GP model", "--gp-local-batch <N>",
     "gp_local: images measured per relaxation round, the worst unmeasured "
     "ones first. Default 1."},
    {"GP model", "--gp-local-batch-growth <N>",
     "gp_local: rounds per extra image in the batch; 0 keeps the batch "
     "fixed. Default 8."},
    {"GP model", "--gp-local-batch-max <N>",
     "gp_local: largest batch. Default 3."},
    {"GP model", "--gp-local-sweep-images <N>",
     "gp_local: bands with at most N interior images measure all of them "
     "each round. Default 0."},
    {"GP model", "--gp-local-jacobi <bool>",
     "gp_local: scale the local block of the band step by the inverse "
     "diagonal of the baseline Hessian. Default false."},
    {"GP model", "--gp-local-grow-radius <angstrom>",
     "gp_local: neighbour radius of the shell that moves with the local "
     "atoms in the local phase; three stalled relaxation rounds widen it by "
     "the same amount, twice at most. 0 keeps the phase set to the local "
     "atoms. Default 3."},
    {"GP model", "--gp-local-safeguard <bool>",
     "gp_local: halve a band step that raises the largest surrogate force "
     "by more than half. Default true."},
    {"GP model", "--gp-local-keep-memory <bool>",
     "gp_local: keep the band quasi-Newton memory across outer iterations "
     "until the models are refitted. Default true."},
    {"GP model", "--gp-local-phase <bool>",
     "gp_local: once the substrate force of a round is under the round "
     "tolerance, hold the far atoms still and finish the local atoms on the "
     "pairs that touch them alone. Default true."},
    {"GP model", "--gp-local-residual <bool>",
     "gp_local: add the local GP residual on top of the pair baseline. "
     "Default true."},
    {"GP model", "--gp-local-sweep <bool>",
     "gp_local: measure every image after each polish instead of the worst "
     "image only. Default false."},
    {"GP model", "--nn-frozen <N>",
     "Keep N frozen atoms nearest to any moving atom in the band, at least "
     "three that do not lie on one line. Zero seeds the count from the "
     "initial activation radius."},
    {"GP model", "--radius-only",
     "Use monotonic radius activation instead of a radius-seeded nearest "
     "neighbour count."},
    {"GP model", "--evict-frozen",
     "Return frozen atoms outside the activation radius to the inactive set. "
     "An explicit positive --nn-frozen takes precedence."},
    {"GP model", "--gp-pair-cutoff <angstrom>",
     "Compact Sexpat pair features with Vesin cutoff lists. Zero keeps "
     "unbounded inverse distances for a molecule and, in a periodic "
     "cell, cuts at half the shortest lattice-row spacing, past which "
     "the minimum image changes. Default 0."},
    {"GP model", "--gp-pair-cutoff-width <angstrom>",
     "C2 switching-shell width. Zero selects min(1 A, cutoff / 5). "
     "Default 0."},
    {"GP model", "--gp-hssvd-objective-contractions <bool>",
     "Use HS-SVD contractions in the hyperparameter objective. Default "
     "true."},
    {"GP model", "--gp-hssvd-dual-chop-tol <tol>",
     "Spectrum-rank truncation tolerance for the dual HS-SVD basis. "
     "Default 1e-6."},
    {"GP model", "--gp-hssvd-dual-randomized-sketch N",
     "Randomized sketch size for the dual eigendecomposition; 0 "
     "disables sketching. Default 0."},
    {"GP model", "--gp-hssvd-dual-lapack-rrr <bool>",
     "Dual eigendecomposition with the arrowhead border and the value-range "
     "cut. The host solver is Eigen's self-adjoint solver; cuSOLVER is used "
     "at one rank when a GPU is present. The flag name is historical. "
     "Default true."},
    {"GP model", "--gp-hssvd-local-active-set-size N",
     "Local active-set size for per-image HS-SVD; 0 uses the default. "
     "Default 0."},
    {"GP model", "--gp-hssvd-local-posterior-active-set-size N",
     "Local posterior active-set size; 0 uses the default. Default 0."},
    {"GP model", "--neb-per-image-min-train N",
     "Minimum training points before a per-image local GP activates. "
     "Default 3."},
    {"GP model", "--neb-per-image-knn N",
     "Neighbor count for per-image local GP conditioning. Default 10."},
    {"GP model", "--gp-map-warm-start <bool>",
     "Transplant the previous MAP fit's curvature record into the next fit "
     "(taken when it describes the new objective); false opens each fit "
     "afresh at the previous optimum. Default false."},
    {"GP model", "--gp-anneal-stage <bool>",
     "Anneal box-ensemble stage before the local hyperparameter fit"},
    {"GP model", "--gp-anneal-budget N",
     "Work units of the stage (0 = what the last local fit spent)"},
    {"GP model", "--gp-anneal-replicas N", "Chains of the anneal stage (4)"},
    {"GP model", "--gp-anneal-every N",
     "Run the stage on every N-th full fit (0 = on the first and on "
     "evidence against the surrogate)"},
    {"Trust / certificates", "--ci-stencil-step ANGSTROM",
     "Central-difference step of the climbing-image index certificate "
     "(0.01, the validation stencil's)"},
    {"GP model", "--gp-variance-subset N",
     "Posterior variances conditioned on the nearest N training "
     "configurations only (0 = the full solve)"},
    {"GP model", "--gp-fps-history N",
     "Rows the hyperparameter optimizer fits on: the farthest-point subset "
     "of N rows plus the latest points when the training set is larger. "
     "0 fits every row. Default 10 (the canonical gprd value)."},
    {"GP model", "--gp-opt-tol <tol>",
     "SCG function and solution tolerance for hyperparameter "
     "optimization. Default 1e-3."},
    {"GP model", "--theta-shift-skip-tol <tol>",
     "Skip a hyperparameter refit when the shift is below this "
     "tolerance. Default 0."},
    {"GP model", "--theta-shift-skip-auto <bool>",
     "Derive the skip tolerance automatically instead of using "
     "--theta-shift-skip-tol. Default false."},
    {"GP model", "--scalefree-trust <bool>",
     "Enable the scale-free trust region (off keeps behavior "
     "image-count invariant). Default false."},
    {"GP model", "--scalefree-tau <tau>",
     "Scale-free trust region tau parameter. Default 0.5."},
    {"GP model", "--ls-prior <bool>",
     "Two-sided chemistry-centered log-Gaussian length-scale prior "
     "(Karvonen). Default true."},
    {"GP model", "--gp-lognormal-magn-prior <bool>",
     "Log-normal prior on the positive signal variance magnSigma2 "
     "(PriorLogNormal) instead of the half-Student-t or half-Cauchy "
     "magnitude prior. Default false."},
    {"GP model", "--gp-ls-seed-chemical-floor <bool>",
     "Floor each pair type's length-scale seed, MAP anchor, and INLA "
     "box at the covalent descriptor scale 1/r_bond. Default false."},
    {"GP model", "--principled-nugget <bool>",
     "Marchildon-Zingg diagonal nugget. Default true."},
    {"GP model", "--gp-subset-failure-escalation <bool>",
     "Refit on every retained row after a hyperparameter fit on the "
     "farthest-point subset fails to converge. false keeps the subset "
     "estimator and escalates only when its objective is not evaluable. "
     "Default true."},
    {"GP model", "--gp-skip-unchanged-subset-fit <bool>",
     "Skip the hyperparameter fit when an append leaves the fit subset and "
     "theta as the last converged fit left them. Default false."},
    {"GP model", "--gp-evidence-refit-trigger <bool>",
     "Refit on the contradiction evidence accumulated by acquired rows "
     "(one nat) instead of on every row whose posterior spread exceeds the "
     "convergence tolerance. Active-posterior refits only. Default false."},
    {"GP model", "--gp-fit-step-stop <bool>",
     "Under the auto stationarity skip, end each hyperparameter fit when "
     "its step falls below the skip test's scale (tolerance times one plus "
     "the parameter norm). false keeps the optimizers' own tolerances. "
     "Default true."},
    {"GP model", "--gp-robust-nu <nu>",
     "Student-t degrees of freedom of the robust row model: each training "
     "configuration is a Gaussian scale mixture fitted by one EM sweep per "
     "full-data rebuild, so a row the model cannot explain (an oracle wall "
     "or hole, a clashing seed) carries the extra noise its own "
     "leave-one-geometry-out misfit prescribes. 0 keeps the Gaussian "
     "likelihood. Default 0."},
    {"GP model", "--gp-initial-log-move <d>",
     "Largest distance, in log-hyperparameter units, the first step of a "
     "cold rgmin MAP fit may move the parameters; 0 leaves the first step "
     "to the solver. Default 1."},
    {"GP model", "--gp-initial-log-move-scope first-step|session",
     "session lowers the opening step of each line search in a cold "
     "session so its first trial moves at most --gp-initial-log-move; "
     "first-step caps the first step of a cold fit only. Default session."},
    {"GP model", "--kappa-max <k>",
     "Condition-number cap for the kernel matrix under --principled-nugget; "
     "0 (or <=1) selects principledKappaMaxDefault. "
     "--principled-nugget false turns the nugget and cap off. Default 0."},
    {"GP model", "--scalapack-block-size N",
     "ScaLAPACK block size; 0 uses the backend default. Default 0."},
    {"GP model", "--scalapack-nprow N",
     "ScaLAPACK process-grid row count; 0 uses the backend default. "
     "Default 0."},
    // -- Trust / certificates ------------------------------------------
    {"Trust / certificates", "--use-adaptive-trust <bool>",
     "Enable the adaptive trust-radius controller. Default false."},
    {"Trust / certificates", "--rho-trust <bool>",
     "Log the rho-trust (CGT agreement) radius alongside the trust "
     "radius. Default false."},
    {"Trust / certificates", "--trust-radius <r>",
     "Fixed trust radius (used unless adaptive trust is enabled). "
     "Default 0.5."},
    {"Trust / certificates", "--trust-adaptive-A <A>",
     "Adaptive trust radius growth factor. Default 1.3."},
    {"Trust / certificates", "--trust-adaptive-floor <f>",
     "Adaptive trust radius floor. Default 0.25."},
    {"Trust / certificates", "--trust-t-min <t>",
     "Minimum trust radius. Default 0.15."},
    {"Trust / certificates", "--trust-delta-explore <d>",
     "Exploration delta for the trust controller. Default 0.35."},
    {"Trust / certificates", "--trust-half-life N",
     "Trust radius decay half-life in appended training rows. Default 50."},
    {"Trust / certificates", "--trust-ratio-at-limit <r>",
     "Trust ratio threshold at the radius limit. Default 0.4."},
    {"Trust / certificates", "--inner-unc-relative <r>",
     "Relative variance halt threshold for inner relaxation. Default 0."},
    {"Trust / certificates", "--unc-convergence <u>",
     "Uncertainty convergence override; negative keeps the engine "
     "default. Default -1."},
    {"Trust / certificates", "--ucb-kappa <k>",
     "UCB acquisition kappa override; negative keeps the engine "
     "default. Default -1."},
    {"Trust / certificates", "--use-triplet <bool>",
     "Triplet-kernel override; unset keeps the engine default."},
    {"Trust / certificates", "--dimer-use-global-gp <bool>",
     "Force the dimer burst to use the global GP instead of a local "
     "one; unset keeps the engine default."},
    {"OCINEB / MMF burst", "--dimer-analytic-curvature <bool>",
     "Use analytic GP curvature independently of the covariance solver; "
     "unset keeps the solver-based default."},
    {"Trust / certificates", "--gp-hutch-probes N",
     "Hutchinson stochastic trace-estimator probe count; negative keeps "
     "the engine default. Default -1."},
    {"Trust / certificates", "--inner-conv-tol <tol>",
     "Inner relaxation convergence tolerance override; negative keeps "
     "the engine default. Default -1."},
    {"Trust / certificates", "--gp-tol-divisor <d>",
     "Divisor applied to the GP convergence tolerance; negative keeps "
     "the engine default. Default -1."},
    {"Trust / certificates", "--num-bigiter-initparam N",
     "Outer-iteration count before reinitializing hyperparameters; "
     "negative keeps the engine default. Default -1."},
    {"Trust / certificates", "--use-prune <bool>",
     "Deprecated and ignored; use --gp-adaptive-prune for a bounded active "
     "set. Emits a warning. Default false."},
    {"Trust / certificates", "--no-prune",
     "Deprecated compatibility spelling; emits a warning and has no effect."},
    {"Trust / certificates", "--variance-accept-tau <tau>",
     "Absolute variance-acceptance threshold. Default 0."},
    {"Trust / certificates", "--variance-accept-tau-relative <tau>",
     "Relative variance-acceptance threshold; negative keeps the "
     "OCINEBConfig default. Default -1."},
    {"Trust / certificates", "--imspe-refit-skip-relative-tol <tol>",
     "Skip an IMSPE-triggered refit below this relative tolerance. "
     "Default 0."},
    // -- Oracle / potential ---------------------------------------------
    {"Oracle / potential", "--list-potentials",
     "List native backends, aliases and build requirements."},
    {"Oracle / potential", "--potential-config <file>",
     "Canonical rgpot PotentialConfig, encoded with Cap'n Proto."},
    {"Oracle / potential", "--potential <name>",
     "One of lj, morse, eam_al, tersoff, cuh2, xtb, gfn2, gfnff, metatomic, "
     "nwchem, "
     "cpmd, cp2k, lammps, skala, uma, mopac, depending on build options. "
     "Default lj."},
    {"Oracle / potential", "--lammps-params <file>",
     "Parameters file for --potential lammps. pair_style, pair_coeff and "
     "type lines name the LAMMPS interaction. Required for lammps."},
    {"Oracle / potential", "--model <path.pt2>",
     "Model path; required for metatomic (.pt) and uma/omol (AOTI .pt2 "
     "UmaPot). "
     "UMA/OMol use an exported AOTI package, not a metatomic TorchScript .pt."},
    {"Oracle / potential", "--device <dev>",
     "Metatomic or UMA execution device, cpu or cuda. Default cpu."},
    {"Oracle / potential", "--task-name <name>",
     "UMA task head. Default omol."},
    {"Oracle / potential", "--oracle-path engine|direct",
     "Reach the potential through its rgpot engine plugin (engine) or the "
     "backend compiled into this binary (direct). Default: the engine for "
     "potentials with a generic engine (UMA, CPMD, CP2K, LAMMPS), direct "
     "for the rest."},
    {"Oracle / potential", "--potential-library PATH",
     "Engine library to load instead of the potential name's default "
     "(engine path)."},
    {"Oracle / potential", "--potential-params FILE",
     "Parameters message handed unread to the engine library, which then "
     "needs no table entry: any rgpot engine plugin loads from "
     "--potential-library and this file. Selects the engine path. TOML: "
     "[oracle.plugin] library_path and params_path."},
    {"Oracle / potential", "--engine-dir DIR",
     "Directory holding the engine libraries (engine path); else "
     "$RGPOT_ENGINE_PATH, the install prefix's lib next to the executable, "
     "the build tree's rgpot subproject, then the loader's search path."},
    {"Oracle / potential", "--uma-charge N", "UMA total charge. Default 0."},
    {"Oracle / potential", "--uma-spin N",
     "UMA spin multiplicity (fairchem atoms.info[\"spin\"]). Default 1."},
    {"Oracle / potential", "--metatomic-rotations N",
     "SO(3) rotational averaging count for metatomic predictions. "
     "Default 0."},
    {"Oracle / potential", "--cpmd-scf-max-iter N",
     "SCF steps one CPMD force call may spend; a call that reaches it "
     "fails and the search rejects the geometry. Default 400."},
    {"Oracle / potential", "--cpmd-scf-convergence TOL",
     "CPMD CONVERGENCE ORBITALS criterion. Default 1e-5."},
    {"Oracle / potential", "--cp2k-max-scf N",
     "Inner SCF steps per OT cycle of one CP2K force call, inside 10 outer "
     "cycles; a call that ends unconverged fails and the search rejects "
     "the geometry. Default 30."},
    {"Oracle / potential", "--cp2k-eps-scf TOL",
     "CP2K EPS_SCF criterion of the default cp2k deck. Default 1e-9."},
    {"Oracle / potential", "--metatomic-lebedev N",
     "Opt-in Lebedev-Laikov node set for SO(3) averaging: 0 (off), "
     "6, 14, or 26. Default 0, which leaves the rotation-count path "
     "unchanged."},
    {"Oracle / potential", "--oracle-ira-align <bool>",
     "Rigid IRA alignment of each geometry onto the reactant "
     "immediately before the oracle energy evaluation. Default false, "
     "so a rotated geometry is evaluated unchanged."},
    {"Oracle / potential", "--metatomic-so3-probe <bool>",
     "Probe SO(3) sensitivity instead of applying the averaging policy. "
     "Default false."},
    {"Oracle / potential", "--metatomic-deterministic <bool>",
     "Force deterministic torch execution. Default false."},
    {"Oracle / potential", "--metatomic-so3-policy <policy>",
     "One of raw, adaptive, always. Default adaptive. Invalid values "
     "exit with an error."},
    {"Oracle / potential", "--metatomic-uncertainty <eV>",
     "Per-atom energy-uncertainty threshold requested from the model's "
     "own uncertainty head, when available. Default 1."},
    {"Oracle / potential", "--max-wall-seconds S",
     "Absolute wall-clock budget shared by the search, every oracle call, "
     "refinement and certificate. On expiry the best measured state is "
     "returned with stop reason wall-clock limit. 0 disables. Default 0."},
    {"Trust / certificates", "--band-refinements N",
     "Certificate-driven band refinement passes; a converged band failing the "
     "CI-adjacent MEP certificate is retried at double the image count. 0 "
     "disables. Default 0."},
    {"Trust / certificates", "--band-certificate-force-scale F",
     "Additional perpendicular true-force threshold (eV/A) at the CI "
     "neighbours. Non-positive disables this requirement. Default 0."},
    {"Trust / certificates", "--first-attempt-wall-seconds S",
     "Wall budget for the coarsest refinement attempt so a grinding band "
     "yields to refinement. 0 uses --max-wall-seconds unchanged. Default 0."},
    {"NEB core", "--saddle-polish-force F",
     "After convergence, Newton-polish the climbing image on the surrogate "
     "(true-force verified, one oracle call per step) until its max true "
     "force in the allowed coordinate subspace is <= F eV/A. Fixed atoms "
     "stay fixed; rigid motions are removed only when they are system "
     "symmetries. The energy "
     "uncertainty left at force F is F^2/(2 lambda); pick F from the barrier "
     "resolution wanted "
     "(F = sqrt(2 lambda w)). 0 disables. Default 0."},
    {"NEB core", "--saddle-polish-max-steps N",
     "Accepted Newton steps the polish may take. Default 8."},
    {"GP model", "--gp-manifold-chart <bool>",
     "Attach a molecular internal-coordinate chart to the classic global "
     "covariance. "
     "Default false preserves the Cartesian pair kernel and its chemical "
     "length scales."},
    {"GP model", "--gp-environment-types <file>",
     "Fixed atom environment types: one index, atomic number, and type per "
     "row. "
     "Preserves atomic numbers and selects the Cartesian pair kernel."},
    {"GP model", "--gp-active-posterior <bool>",
     "Fit active corrections to the retained full GP when minimum-mode "
     "predictions remain trusted. Default false."},
    {"GP model", "--gp-environment-residuals <bool>",
     "Enable active corrections and compare pair, SOAP and pair+SOAP using "
     "conditional NLML and whole-geometry LOO. Uses rgdesc (or featomic). "
     "Default false."},
    {"GP model", "--gp-metric-kernel <off|soap|ace|morse>",
     "Enable active corrections and add the Matern pullback kernel of the "
     "named descriptor chart, whose gradient covariance is the ridge "
     "pullback metric, alone and on top of the selected correction. "
     "Selected by conditional NLML and whole-geometry LOO. Uses rgdesc. "
     "Default off."},
    {"GP model", "--gp-metric-kernel-only <bool>",
     "Use the pullback-metric kernel alone as the active correction "
     "whenever it conditions, without the evidence comparison. "
     "Default false."},
    {"GP model", "--gp-atomic-environments <bool>",
     "Fit a variational GP using representative atomic SOAP environments. "
     "Retains every measured energy and moving-atom force. Default false."},
    {"GP model", "--gp-prior-mean-statistic <mean|max>",
     "Statistic of the residual training energies the GP reverts to away "
     "from its data. mean lets a surrogate relaxation find lower energy along "
     "every coordinate the rows never varied; max makes such extrapolation "
     "uphill so the band relaxes where the data supports it. Default mean."},
    {"GP model", "--gp-additive-pair-residuals <bool>",
     "Compare an additive two-body correction (one squared exponential per "
     "pair type on the inverse distance, summed over pairs) alone and on top "
     "of the pair correction in every active refit. One measured row then "
     "moves every pair of its type. Default false."},
    {"Oracle / potential", "--nwchem-basis <name>",
     "NWChem Gaussian basis (default sto-3g). Needs -Duse_rgpot_nwchem=true "
     "and NWCHEMC_LIBRARY / RGPOT_NWCHEMC_ENGINE at runtime."},
    {"Oracle / potential", "--nwchem-theory <name>",
     "NWChem theory: scf|dft|b3lyp|blyp|pbe0|pbe|... Default scf. DFT "
     "paths emit a dft input block with iterations 200."},
    {"Oracle / potential", "--nwchem-scf-type <name>",
     "HF: rhf|uhf|rohf. DFT: pass the XC name here (e.g. b3lyp), not uhf; "
     "open shell is --nwchem-multiplicity. Default rhf."},
    {"Oracle / potential", "--nwchem-dft-xc <name>",
     "DFT XC (e.g. b3lyp). Promoted into scf-type when scf-type is still "
     "rhf|uhf|rohf; with theory scf, theory is promoted to dft."},
    {"Oracle / potential", "--nwchem-dft-energy-convergence <tol>",
     "Optional DFT energy convergence in Hartree; 0 keeps the NWChem "
     "default. Default 0."},
    {"Oracle / potential", "--potential mopac",
     "OpenMOPAC via rgpot::MOPACPot (dlopen libmopacc.so). Needs "
     "-Duse_rgpot_mopac=true and MOPACC_LIBRARY / RGPOT_MOPACC_ENGINE."},
    {"Oracle / potential", "--mopac-charge N",
     "Net charge for --potential mopac. Default 0."},
    {"Oracle / potential", "--mopac-spin N",
     "OpenMOPAC spin excitations (not multiplicity). Default 0."},
    {"Oracle / potential", "--mopac-model N",
     "OpenMOPAC model index. Default 4 (AM1)."},
    {"Oracle / potential", "--nwchem-charge N",
     "Total molecular charge. Default 0."},
    {"Oracle / potential", "--nwchem-multiplicity N",
     "Spin multiplicity 2S+1 (default 1; use 2 for doublets). Open shell "
     "is mult, not scf-type uhf; mult>1 adds odft to the dft block."},
    // -- Output / report --------------------------------------------
    {"Output / report", "--output <path.h5>",
     "HDF5 output path. Default gpr_neb_out.h5. Holds the per-outer GP "
     "trace (schema gprn-gp-trace/2) unless --gp-trace false, or the whole "
     "band with --full-h5 true; with neither no file is written. The band "
     "itself is in --write-con and its corpus."},
    {"Output / report", "--gp-trace <bool>",
     "Record the per-outer GP trace of what the loop already holds (band "
     "energies, measured mask, NEB force norms, acquisition variance, "
     "hyperparameters, oracle calls) into --output. Costs no posterior "
     "evaluation. Default true."},
    {"Output / report", "--full-h5 <bool>",
     "Write the whole band to --output in the shared NEB band layout: "
     "/path, /metadata (atomic numbers, cell), 2-D /training, /summary and "
     "/trace, with schema attribute neb-band/1. Default false."},
    {"Output / report", "--con-output <neb.con>", "Same file as --write-con."},
    {"Output / report", "--write-con <neb.con>",
     "Write a multi-frame readcon spec-v3 file with per-image energy "
     "and neb_band/neb_bead metadata. The first frame also carries the run "
     "summary under neb_summary (barriers, oracle calls, convergence)."},
    {"Output / report", "--oracle-stencil <measurements.json>",
     "Measure a full Cartesian validation stencil on MPI ranks at the final "
     "saddle and retain energies and gradients."},
    {"Output / report", "--oracle-stencil-step <Angstrom>",
     "Central-difference displacement for the validation stencil. Default "
     "0.01."},
    {"Output / report", "--trace-band-history <bool>",
     "Add to the GP trace a global posterior snapshot per outer iteration "
     "(mean, gradient and joint variance of the global GP at every image, "
     "/trace/<outer>/global_gp), and with --trace-con the spec-v3 trace "
     "file. Costs one posterior evaluation of the band per outer "
     "iteration. Default false."},
    {"Output / report", "--no-trace-band-history",
     "Force --trace-band-history off without taking a value."},
    {"Output / report", "--trace-con <neb_trace.con>",
     "Trace output path when --trace-band-history is set."},
    {"Output / report", "--gp-report-level N",
     "GP fit reporting verbosity: 0 quiet, 1 warnings, 2 fit summaries, "
     "3 deep internals. Default 0."},
    {"Output / report", "--profile-predict-mean <bool>",
     "Time-split the mean prediction path. Default false."},
    {"Output / report", "--profile-energy-split <bool>",
     "Time-split the energy prediction path. Default false."},
    {"Output / report", "--profile-gradient-split <bool>",
     "Time-split the gradient prediction path. Default false."},
    {"Output / report", "--mlflow-store <dir>",
     "Write the run to an MLflow file store (mlruns) directly from this "
     "process."},
    {"Output / report", "--mlflow-tracking-uri <uri>",
     "Stream the run to a running MLflow tracking server "
     "(for example http://localhost:5000)."},
    {"Output / report", "--mlflow-experiment <name>",
     "MLflow experiment name."},
    {"Output / report", "--mlflow-run-name <name>", "MLflow run name."},
    {"Output / report", "--mlflow-tag <key=value>",
     "MLflow run tag; repeatable."},
    {"Output / report", "--mlflow-timeout-seconds <s>",
     "Timeout per MLflow REST request. Default 10."},
    // -- Diagnostics ---------------------------------------------------
    {"Diagnostics", "--verbose",
     "Verbose run logging (GPNEBConfig::verbose = true). Default on. "
     "Cancels a preceding --quiet."},
    {"Diagnostics", "--quiet",
     "Suppress verbose run logging (GPNEBConfig::verbose = false). "
     "Default off. Cancels a preceding --verbose; last flag wins."},
    {"Diagnostics", "--dump-cli-args",
     "Print every CliArgs field as a sorted key=value line, then exit "
     "0."},
    {"Diagnostics", "--params <file>",
     "Repeat the command stored in a resolved-parameter record. The file "
     "is the only argument."},
    {"Diagnostics", "--no-cite",
     "Suppress end-of-run citation banner on standard error. Default off. "
     "GPRIDGE_NO_CITE=1 also suppresses it."},
};

}  // namespace gprn::driver

#endif  // GPRIDGE_DRIVERS_GPRN_FLAGDOCS_H
