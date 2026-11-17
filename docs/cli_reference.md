# gprn CLI reference

`gprn` is the GP-accelerated NEB chain driver, built from `main_neb.cpp`.
It requires a meson build with tests enabled:

```
meson setup builddir -Dwith_tests=true -Duse_readcon=true
meson compile -C builddir
./builddir/gprn --reactant r.con --product p.con --potential lj
```

Every flag is read from `CliArgs` in `main_neb.cpp` and parsed declaratively against an `Argum::Parser` (vendored at `thirdparty/argum.h`, the same header-only parser eOn's client uses).
Defaults are the field initializers in that struct, verified against the source, not guessed.
`--help` / `-h` prints the same grouping as this reference, generated from the same table this document is written from.
Boolean flags take an explicit value: `true`, `1`, `yes`, or `on` count as true, anything else (including a bare omission of the flag) is false; `--no-three-phase-picker` and `--no-seed-full-chain` and `--no-trace-band-history` and `--no-prune` are the only flags that force `false` without taking a value.

The "GP model" section groups every `--gp-*` flag with the acquisition, uncertainty, hyperparameter, trust, and training-chain seeding options.

A TOML file passed through `--config` supplies defaults that explicit CLI options override.
A Cap'n Proto binary file overrides the covered NEB/MMF fields after CLI parsing.
See `configuration.md` for an example, precedence rules, and the exact binary field list.

## Diagnostics

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--help` / `-h` | flag | n/a | Print the grouped flag listing and exit 0. |
| `--verbose` | flag | on | Verbose run logging (`GPNEBConfig::verbose = true`). Cancels a preceding `--quiet`. |
| `--quiet` | flag | off | Suppress verbose run logging (`GPNEBConfig::verbose = false`). Cancels a preceding `--verbose`; whichever appears last on the command line wins. |
| `--dump-cli-args` | flag | n/a | Print every `CliArgs` field as a sorted `key=value` line and exit 0. Used as the equivalence harness for the CLI parser; does not require the run to actually start. |

## NEB core

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--reactant <r.con>` | path | required unless supplied in TOML | Reactant endpoint geometry. |
| `--product <p.con>` | path | required unless supplied in TOML | Product endpoint geometry. |
| `--config <run.toml\|params.bin>` | path | none | TOML defaults or binary NEB/MMF overrides; requires a build with `use_capnp=true`. |
| `--nimages N` | int | 8 | Number of intermediate NEB images (excluding endpoints). `--nimages 8` builds 10 images (8 interior + 2 endpoints). |
| `--nebmode <mode>` | string | `gp_oie` | One of `standard`, `oie`, `aie`, `gp_aie`, `gp_oie`, `gp_local`. `gp_local` relaxes the band on a pair-additive spline baseline plus a local GP residual and measures one image per outer iteration. `gp_local` is command-line only: the configuration schema accepts the other five modes and has no keys for the flags marked `gp_local:`. Unknown values exit with an error. |
| `--climbing-image <bool>` | bool | true | Enable the climbing-image variant. |
| `--climbing-image-converged-only <bool>` | bool | true | Require force convergence only at the active climbing image; false requires the whole band to converge. |
| `--ci-activation-tol <eV/A>` | double | 0.5 | Absolute force tolerance that arms CI activation (eOn `ci_after`). |
| `--ci-activation-factor <f>` | double | 0.8 | Relative force factor that arms CI activation (eOn `ci_after_rel`). |
| `--converged-force <eV/A>` | double | 0.05 | Force tolerance in the selected convergence norm. |
| `--convergence-force-norm <norm>` | string | `auto` | `l2`, `linf`, or `max_force_on_atom`. `auto` keeps the atomic saddle and Euclidean whole-band defaults. The TOML key is `band.convergence_force_norm`. |
| `--max-iterations N` | int | 200 | Maximum outer NEB iterations. |
| `--spring-constant <k_max>` | double | 5.0 | NEB spring constant ceiling (`k_max`). The eOn energy-weighted taper still varies k between `0.1*k_max` and `k_max` by image energy. 5.0 is the eOn default; at 0.1 a steep exothermic band tears within one relaxation. |
| `--spring-constant-min <k_min>` | double | -1.0 | Spring constant floor for the variable-spring taper. Negative derives `0.1*k_max`. |
| `--neb-max-inner-iter N` | int | 0 | Cap on inner GP relaxation steps per outer iteration. Nonpositive uses condition-driven relaxation instead of a fixed cap. |
| `--neb-reparam-period N` | int | 0 | Reparameterization period (compatibility knob). |
| `--neb-reparam-tol <tol>` | double | -1.0 | Reparameterization tolerance (compatibility knob). |
| `--neb-eon-inner-mode <bool>` | bool | false | Use the eOn-style inner relaxation loop. |
| `--geometric-spring <bool>` | bool | false | Use geometric (arc-length aware) spring forces instead of the plain NEB spring. |
| `--uncertainty-aware-projection <bool>` | bool | false | UA-NEB: remove the tangent component of the band force in the surrogate's Sigma^-1 force-variance metric instead of the Euclidean one (DOI 10.48550/arxiv.2605.24401), so a direction the model has not resolved steers the band less than one it has. Off leaves the projection arithmetic untouched. |
| `--kernel-support-freezes-band <bool>` | bool | true | Stop the whole band when any image is outside kernel support. False holds that image and keeps relaxing the images still inside support. |
| `--oie-fixed-point-measured-step <bool>` | bool | true | OIE fixed-point iteration uses the measured step rather than the predicted one. |
| `--oie-fixed-point-reparam <bool>` | bool | true | Reparameterize inside the OIE fixed-point loop. |
| `--oie-hook-reparam <bool>` | bool | true | Reparameterize at the OIE hook point. |
| `--saddle-polish-force F` | float | 0 | After convergence, Newton-polish the climbing image on the surrogate (true-force verified, one oracle call per step) until the maximum per-atom norm of the true force in the allowed coordinate subspace is <= F eV/A. Fixed atoms stay fixed; rigid motions are removed only when they are system symmetries. The energy uncertainty left at force F is F^2/(2 lambda); pick F from the barrier resolution wanted (F = sqrt(2 lambda w)). 0 disables. Default 0. |
| `--saddle-polish-max-steps N` | int | 8 | Accepted Newton steps the polish may take. Default 8. |

## Path initialization

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--idpp <bool>` | bool | false | Seed the initial band with image-dependent pair potential (IDPP) relaxation. |
| `--sidpp <bool>` | bool | true | Sequential IDPP seeding (eOn default). |
| `--sidpp-alpha <a>` | double | 0.33 | SIDPP step-size parameter. |
| `--sidpp-geodesic <bool>` | bool | false | Use inverse-distance geodesic interpolation for SIDPP (Zhu-Thompson-Martinez 2019) instead of Cartesian. |
| `--relative-neighborhood-graph <bool>` | bool | false | Build the shared internal-coordinate set from Toussaint relative-neighborhood graphs instead of Gabriel graphs. |
| `--gp-geodesic-image-prior <bool>` | bool | false | Add the soft geodesic heat-kernel prior term to image placement (see [the soft geodesic heat-kernel prior](https://theochemui.github.io/gpridge/explanation/theory/soft_geodesic_heat_kernel.html)). |
| `--endpoint-assign <bool>` | bool | true | Align the product onto the reactant frame via Kabsch+Hungarian (through IRA) before interpolation, only when the match preserves atom identity. |
| `--endpoint-assign-kmax <k>` | double | 1.8 | libira `km_factor` used only by `--midrun-realign`; endpoint assignment itself is pure Kabsch+Hungarian. |
| `--midrun-realign <bool>` | bool | false | IRA-align each image onto its predecessor at the reparam cadence. GP-transparent. |
| `--seed <N>` | uint | 42 | RNG seed. |
| `--geodesic-retraction <bool>` | bool | false | With a geodesic path, retract every band step in the image's internal coordinates (true) or take the Cartesian step (false). Default false. |
| `--neb-hold-refined-spacing <bool>` | bool | true | A refined band attempt holds the chord-leak equidistribution spacing through spring rest lengths. Off: the resampled band relaxes under the plain springs. |

`--seed-full-chain` lives under "GP model" below (it decides how the GP training set is seeded, not how the path is initialized).

## L-BFGS inner relaxation

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--neb-band-engine <kind>` | string | `rg-lbfgs` when rgmin is linked, else `internal-lbfgs` | Inner-band stepper. `rg-lbfgs` is rgmin L-BFGS and the production default when `USE_RGMIN`. `rg-fire` is rgmin FIRE2 (eOn's band default; the NEB force is non-conservative). `rg-saddle` is rgsaddle BandSession (`RgsaddleBandEngine`) when `rgsaddle_library` loads; it needs `--rgsaddle-library` and does not need rgmin. `rg-saddle-rtr` is rgsaddle's Riemannian trust region on the band. `rg-saddle-ode12r` is rgsaddle's ODE12r adaptive Euler integrator on the projected band force (Makri, Ortner and Kermode 2019), one band evaluation per trial, accepted or not; `rg-saddle-ode12r-exp` applies the per-image exponential metric of Packwood et al. (2016) inside the band projection (Makri's Eq. 9 and 10), the energy scale estimated on the first step (rgsaddle ABI minor 22); that band converges on the metric residual the library reports, not on the surrogate perpendicular force, which does not vanish on the metric's minimum energy path. `internal-lbfgs` is the parity harness. Unknown names exit 1. |
| `--neb-lbfgs-max-move <A>` | double | 0.1 | Unweighted per-atom Cartesian displacement cap in Angstrom. |
| `--neb-lbfgs-memory N` | int | 20 | L-BFGS history length. |
| `--neb-lbfgs-inverse-curvature <c>` | double | 0.01 | Initial inverse-curvature scale. |
| `--neb-lbfgs-finite-difference <eps>` | double | 1e-6 | Finite-difference step for curvature estimation. |
| `--neb-lbfgs-auto-scale <bool>` | bool | true | Auto-scale the initial Hessian approximation. |
| `--neb-lbfgs-angle-reset <bool>` | bool | true | Reset history on a large angle change between successive directions. |
| `--neb-lbfgs-distance-reset <bool>` | bool | true | Reset history on a large step-distance change. |
| `--neb-lbfgs-sketch-history N` | int | 0 | Sketched-Hessian history size; 0 uses standard L-BFGS. |
| `--neb-lbfgs-sketch-seed <N>` | uint64 | 1 | RNG seed for the sketched Hessian. |
| `--neb-lbfgs-sketch-h0-rank N` | int | 0 | Sketched H0 rank; 0 uses a scalar H0. |
| `--neb-lbfgs-sketch-h0-eps <eps>` | double | 1e-3 | Sketched H0 regularization. |

## OCINEB / MMF burst

Interleaved NEB and MMF dimer bursts on the climbing-image image; a port of eOn's `OCINEBController`.

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--use-mmf <bool>` | bool | false | Enable the OCINEB dimer-burst controller on the CI image. |
| `--rg-minmode-dimer <bool>` | bool | false | RgMinMode Dimer (Jónsson/Heyden) for the climbing-image burst. Default false keeps AtomicDimer. |
| `--mmf-trigger-force <eV/A>` | double | 0.0 | Force threshold that triggers a burst; 0 disables the trigger. |
| `--mmf-trigger-factor <f>` | double | 0.31 | Relative trigger factor (`lambda_rel`). |
| `--mmf-max-steps N` | long | 0 | Max dimer steps per burst; 0 uses condition-driven stopping. |
| `--mmf-angle-tol <cos>` | double | 0.85 | Alignment cosine tolerance for the dimer rotation. |
| `--mmf-max-phases N` | int | 0 | Max burst phases; 0 uses condition-driven stopping. |
| `--mmf-max-inner-iter N` | int | 0 | Max dimer inner iterations per phase. |
| `--dimer-kappa-beta LENGTH` | double | 0 | Xiao basin constrained dimer switching length; 0 disables, paper uses 5 A. Available in gprd and gprn; requires RGSADDLE_LIBRARY with the kappa force ABI. |
| `--mmf-max-rot-iter N` | int | 10 | Max dimer rotation iterations. |
| `--mmf-eval-image1 <bool>` | bool | true | Evaluate image 1 during the burst. |
| `--mmf-perturb <A>` | double | 0.05 | Perturbation distance along the dimer mode. |
| `--mmf-keep-improving <bool>` | bool | true | Keep a partial burst result when force still drops instead of discarding it. |
| `--mmf-imspe-soft-threshold <t>` | double | 0.0 | Soft IMSPE threshold gating the burst. |
| `--mmf-handoff-policy <policy>` | string | auto selects gp-band-fallback for GP bands and adaptive otherwise | Dimer handoff: auto, adaptive, or gp-band-fallback. Adaptive follows the force and posterior certificates; gp-band-fallback also requires a trap or information exhaustion for the first refinement. Default auto selects gp-band-fallback for GP bands and adaptive otherwise. |
| `--dimer-analytic-curvature <bool>` | bool | see description | Use analytic GP curvature independently of the covariance solver; unset keeps the solver-based default. |

## Acquisition / OIE

`--acquisition`, `--uncertainty-mode`, and `--hyperparameter-mode` / `--hyperparameter-objective` live under "GP model" below.

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--three-phase-picker <bool>` / `--no-three-phase-picker` | bool | true | Use the three-phase acquisition picker. |
| `--restricted-variance-acquisition <bool>` | bool | false | Oracle an interior image whose proposed-position energy variance exceeds the fitted likelihood noise s^2. |
| `--oie-evals N` | int | 1 | Oracle evaluations requested per OIE iteration. |
| `--use-psis-laplace <bool>` | bool | false | Use Pareto-smoothed importance sampling for the Laplace posterior. |
| `--use-psis-deterministic <bool>` | bool | true | Use deterministic PSIS resampling. |
| `--use-delta-method <bool>` | bool | false | Use the delta-method correction for the Laplace posterior. |
| `--rff-features N` | int | 0 | Random Fourier Features count; 0 disables the RFF model; auto selects the count by held-out validation against the exact GP. |
| `--rff-force-tol-fraction <fraction>` | double | 0 | Fraction of the 0.0514221 eV/A force tolerance allowed as random-feature force error. 0 derives it from the gradient noise so the error cannot move a converged decision. |

## GP model

These options configure the GP surrogate.
The table includes every `--gp-*` flag and the controls for acquisition, uncertainty mode, hyperparameters, trust metric, and training-chain seeding.

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--acquisition <name>` | enum | `tpe` | One of `ucb`, `imspe`, `ei`, `max_variance`, `thompson`, `priorityCascade` (or `priority_cascade`), `tpe`, `psbax`. Unknown values exit with an error. |
| `--predict-sum <compensated\|scheme1\|scheme2\|kernel_float>` | string | `compensated` | Predict product. `compensated` sums each TwoProductFMA expansion and rounds once, and is the default. `scheme1` is Ozaki Scheme I, `scheme2` is Ozaki Scheme II, and `kernel_float` is the Scheme II product formed with kernel_float vectors. |
| `--gp-variance-convention <latent\|predictive>` | string | `latent` | Reported posterior variance: `latent` (nugget-free) or `predictive` (nugget included). |
| `--uncertainty-mode <mode>` | string | `map` (when unset) | One of `map`, `laplace`, `laplace-slice` (or `laplace_slice`), `eb`, `svgd`, `bma`. Unknown non-null values exit with an error. |
| `--hyperparameter-mode <mode>` | string | `rgmin:lbfgs` when unset outside a classic profile; `scg` for classic profiles | One of `map_lbfgs` (or `lbfgs`, `bb`), `scg`, `inla`, and `rgmin:<method>` when rgmin is linked. |
| `--rgsaddle-library <FILE>` | path | `$RGSADDLE_LIBRARY` | Path to `librgsaddle.so`. Unset, the `RGSADDLE_LIBRARY` environment variable is read. When a path is known, the converged saddle is tested for index 1 by a lowest-mode session on the true surface and the curvature is reported; no path leaves the test off. Also required by the `--neb-band-engine rg-saddle*` engines, `--rgsaddle-refine`, and `--sella-min`. |
| `--index-test <kind>` | string | `lanczos` | Lowest-mode kind for the rgsaddle index test: `lanczos` or `dimer`. `dimer` is RgMinMode Jonsson/Heyden plane rotation. Needs `--rgsaddle-library`. |
| `--rgsaddle-refine <bool>` | bool | false | After the band converges, refine its maximum with a partitioned rational function optimization on the true surface (rgsaddle SellaSaddle, order 1). Needs `--rgsaddle-library`. Its oracle cost is reported apart from the search. |
| `--sella-min <bool>` | bool | false | After the index test, settle with rgsaddle SellaMin on the true surface. Needs `--rgsaddle-library`. |
| `--hyperparameter-objective <mode>` | string | `nlml` (when unset) | One of `loo` (or `loocv`, `loo_cv`), `local-loo` (or `local_loo`), `nlml`. |
| `--trust-metric <metric>` | string | `emd` | One of `max1dlog` (or `max_1d_log`), `rmsd`, `emd`. Earth Mover's Distance is the production default (see [GP-OIE trust controls](https://theochemui.github.io/gpridge/howto/gpneb.html#gp-oie-trust-controls)); `max1dlog` is the retired Koistinen 2017 metric. |
| `--seed-full-chain <bool>` / `--no-seed-full-chain` | bool | false | Seed GP training data from the full initial chain rather than only the endpoints. |
| `--gp-model-profile <profile>` | string | `extended` | One of `chemgp` (or `chem_gp`, `CHEMGP`), `gprd_zbl` (or `gprd-zbl`, `GPRD_ZBL`, `zbl`); any other value falls back to `extended`. |
| `--gp-zbl-prior-mean <bool>` | bool | false | Use the switched ZBL residual prior mean (see [the switched ZBL residual prior mean](https://theochemui.github.io/gpridge/explanation/theory/switched_zbl_prior_mean.html)). |
| `--gp-learn-noise <bool>` | bool | false | Learn the likelihood noise as a hyperparameter. Only takes effect under the NLML hyperparameter objective. |
| `--gp-no-output-norm <bool>` | bool | false | Disable output (energy/force target) normalization. |
| `--gp-hssvd <bool>` | bool | true | Use the HS-SVD stable-basis solver. |
| `--gp-hssvd-objective-contractions <bool>` | bool | true | Use HS-SVD contractions in the hyperparameter objective. |
| `--gp-hssvd-dual-chop-tol <tol>` | double | 1e-6 | Spectrum-rank truncation tolerance for the dual HS-SVD basis. |
| `--gp-hssvd-dual-randomized-sketch N` | int | 0 | Randomized sketch size for the dual eigendecomposition; 0 disables sketching. |
| `--gp-hssvd-dual-lapack-rrr <bool>` | bool | true | Use LAPACK RRR for the dual eigendecomposition (production default; dual-routes on the nobs x nobs kernel instead of the full N x N kernel). |
| `--gp-hssvd-local-active-set-size N` | int | 0 | Local active-set size for per-image HS-SVD; 0 uses the default. |
| `--gp-hssvd-local-posterior-active-set-size N` | int | 0 | Local posterior active-set size; 0 uses the default. |
| `--neb-per-image-min-train N` | int | 3 | Minimum training points before a per-image local GP activates. |
| `--neb-per-image-knn N` | int | 10 | Neighbor count for per-image local GP conditioning. |
| `--gp-opt-tol <tol>` | double | 1e-3 | SCG function and solution tolerance for hyperparameter optimization. |
| `--theta-shift-skip-tol <tol>` | double | 0.0 | Skip a hyperparameter refit when the shift is below this tolerance. |
| `--theta-shift-skip-auto <bool>` | bool | false | Derive the skip tolerance automatically instead of using `--theta-shift-skip-tol`. |
| `--scalefree-trust <bool>` | bool | false | Enable the scale-free trust region (off keeps behavior image-count invariant). |
| `--scalefree-tau <tau>` | double | 0.5 | Scale-free trust region tau parameter. |
| `--ls-prior <bool>` | bool | true | Two-sided chemistry-centered log-Gaussian length-scale prior (Karvonen). |
| `--gp-lognormal-magn-prior <bool>` | bool | false | Log-normal prior on the positive signal variance `magnSigma2` (`PriorLogNormal`) instead of the half-Student-t or half-Cauchy magnitude prior. |
| `--principled-nugget <bool>` | bool | true | Marchildon-Zingg diagonal nugget. |
| `--kappa-max <k>` | double | 0.0 | Condition-number cap for the kernel matrix under `--principled-nugget`. 0 (or <=1) selects `principledKappaMaxDefault` (~1/sqrt(eps)). `--principled-nugget false` turns the nugget and cap off. |
| `--gp-initial-log-move <d>` | double | 1.0 | Largest distance, in log-hyperparameter units, the first step of a cold rgmin MAP fit may move the parameters; 0 leaves the first step to the solver. Available in gprd and gprn. |
| `--gp-initial-log-move-scope <scope>` | enum (`first-step`, `session`) | session | `session` bounds the opening step of each line search in an rgmin session that started cold, from the gradient norm at the cold start, so the first trial moves at most `--gp-initial-log-move`; `first-step` caps only the first step of a cold fit through the solver's move cap. Available in gprd and gprn. |
| `--gp-output-scale-floor <bool>` | bool | false | Floor the output standardization scale at sqrt(jitter) times the RMS gradient times the RMS geometry spread, so a near-flat energy target does not amplify the standardized gradient targets without bound. Available in gprd and gprn. |
| `--gp-virtual-obs <bool>` | bool | false | Add virtual observations to the GP training set (`GPNEBConfig::use_virtual_observations`). |
| `--gp-virtual-obs-noise <s>` | double | 0.04 | Noise assigned to virtual observations (`virtual_obs_noise`); only consulted when `--gp-virtual-obs` is on. |
| `--gp-drift-budget <bool>` | bool | true | Budget the hyperparameter drift permitted between refits (`use_drift_budget`). |
| `--gp-channel-survey <bool>` | bool | false | Survey reaction channels before committing the band (`channel_survey`). |
| `--gp-geodesic-prior <bool>` | bool | false | Enable the geodesic heat-kernel prior term (`use_geodesic_prior`). See also `--gp-geodesic-image-prior`. |
| `--gp-chem-hyper <bool>` | bool | false | Chemistry-factorized hyperparameter parameterization (`use_chem_factorized_hyper`). |
| `--gp-adaptive-prune <bool>` | bool | true | Drop training observations whose exact block downdate moves no band energy by one likelihood sigma (`use_adaptive_prune`). Default on; `--gp-adaptive-prune false` restores the unbounded set. A build without readcon-db cannot keep pruned rows and exits 2 unless this is false and `--gp-observation-archive` is `off`. |
| `--gp-observation-archive <off\|auto\|dir>` | string | `auto` | Persist every oracle evaluation in a readcon-db corpus. `auto` derives a directory beside `--output`. Requires `-Duse_readcon=true` so `use_readcon_db` can enable; without that feature, `auto` is not off and gprn exits 2. |
| `--gp-adaptive-prune-growth N` | int | 5 | Training-set growth between adaptive-prune passes (`adaptive_prune_growth`); only consulted when `--gp-adaptive-prune` is on. |
| `--gp-adaptive-prune-max N` | int | 0 | Hard ceiling on training observations at prune points. Zero leaves the set unbounded. The publication command passes 128. Rows within one kernel length of the live band are kept. |
| `--gp-resolution-dedup <bool>` | bool | true | Admit an acquisition as a training row only when it is farther from every existing row than the model can resolve. |
| `--gp-refit-cadence N` | int | 5 | Training-set appends between full hyperparameter refits. |
| `--gp-outer-budget-per-image <bool>` | bool | false | Read `--max-iterations` as a budget per image rather than per run. |
| `--gp-variance-spread-factor <x>` | double | 0.0 | Treat the band posterior as resolved only when its worst image is within this multiple of its typical image. 0 disables the companion test. |
| `--scalapack-block-size N` | int | 0 | ScaLAPACK block size; 0 uses the backend default. |
| `--scalapack-nprow N` | int | 0 | ScaLAPACK process-grid row count; 0 uses the backend default. |
| `--gp-local-tier <bool>` | bool | false | Run the per-image local tier under the classic joint profiles: each interior image predicts from its own model of its k nearest rows, and the global model is promoted to a prior-mean-aware random-feature regulariser once every interior image is local, so the exact global model stops growing with the training set. Default false. |
| `--gp-nonperiodic <bool>` | bool | false | Use an isolated molecular GP and band independently of the CON vacuum box. Exclude molecular rigid rotations in dimer searches. Default false. |
| `--gp-seed-con-forces <bool>` | bool | false | Seed training from a finite energy and a complete force section already stored in the input CON. Default false: the oracle evaluates that geometry. |
| `--molecular-rigid-motion <bool>` | bool | false | Remove whole-molecule translation and rotation from the tangents, spring lengths, forces and trial steps of an isolated, fully free molecular band. |
| `--gp-pair-cutoff <angstrom>` | float | 0 | Compact Sexpat pair features with Vesin cutoff lists. Zero keeps unbounded inverse distances for a molecule and, in a periodic cell, cuts at half the shortest lattice-row spacing, past which the minimum image changes. Default 0. |
| `--gp-pair-cutoff-width <angstrom>` | float | 0 | C2 switching-shell width. Zero selects min(1 A, cutoff / 5). Default 0. |
| `--gp-frozen-activation-distance <angstrom>` | float | 0 | Radius around the moving atoms within which frozen atoms enter the kernel. Zero keeps the loader default of 5 A. Default 0. |
| `--nn-frozen <N>` | int | 0 | Keep `N` frozen atoms nearest to any moving atom in the band. Fewer than three anchors, or anchors on one line, leave a rigid rotation of the moving atoms that pair distances do not see, so the count rises to the nearest anchors that span a plane when the frozen atoms offer them. Zero seeds the count from the initial activation radius. |
| `--radius-only` | flag | off | Use monotonic radius activation instead of a radius-seeded nearest-neighbour count. |
| `--evict-frozen` | flag | off | Return frozen atoms outside the activation radius to the inactive set. An explicit positive `--nn-frozen` takes precedence. |
| `--gp-local-fraction <f>` | float | 0.1 | `gp_local`: atoms whose endpoint displacement reaches `f` times the largest endpoint displacement carry the GP residual's gradient rows. |
| `--gp-local-radius <angstrom>` | float | 0 | `gp_local`: moving atoms within this distance of a selected atom join that set. |
| `--gp-local-window <N>` | int | 16 | `gp_local`: retained observations in the residual model. |
| `--gp-local-trust <angstrom>` | float | 0.3 | `gp_local`: largest displacement of an image's local atoms from its last measurement during one relaxation; the measured energy error adapts it. |
| `--gp-local-pair-split <angstrom>` | float | 7 | `gp_local`: baseline pairs beyond this distance are summed once per round and held as a linear model through its band steps; 0 sums every pair on every step. |
| `--gp-local-pair-tail-refresh <angstrom>` | float | 0 | `gp_local`: atom displacement that also resums the baseline tail inside a round; 0 resums only at round starts. |
| `--gp-local-far-trust <angstrom>` | float | 0.5 | `gp_local`: the same bound on the remaining coordinates. |
| `--gp-local-inner-max <N>` | int | 20 | `gp_local`: band quasi-Newton iterations per relaxation round. |
| `--gp-local-inner-tol <factor>` | float | 0.5 | `gp_local`: surrogate band force, as a fraction of the convergence force, at which a relaxation round stops. |
| `--gp-local-refit-every <N>` | int | 4 | `gp_local`: rebuild the residual model on the refitted baseline every `N` outer iterations. |
| `--gp-local-refit-iters <N>` | int | 0 | `gp_local`: marginal-likelihood iterations of the residual seed fit; 0 keeps the data-spacing seed. A band without a pair baseline always fits. |
| `--gp-local-noise <sigma>` | float | 1e-3 | `gp_local`: standard deviation of the energy and gradient channels of both models. |
| `--gp-local-pair-cutoff <angstrom>` | float | 9.5 | `gp_local`: cutoff of the pair-additive spline baseline fitted to every measured force; 0 disables the baseline. |
| `--gp-local-pair-spacing <angstrom>` | float | 0 | `gp_local`: knot spacing of the baseline radial function; 0 derives it from the force tolerance (0.05 at 0.01 eV/A, scaling as the fourth root). |
| `--gp-local-initial-sweep <bool>` | bool | true | `gp_local`: measure every interior image of the seeded band before the first relaxation. |
| `--gp-local-batch <N>` | int | 1 | `gp_local`: images measured per relaxation round, the worst unmeasured ones first. |
| `--gp-local-batch-growth <N>` | int | 8 | `gp_local`: rounds per extra image in the batch; 0 keeps the batch fixed. |
| `--gp-local-batch-max <N>` | int | 3 | `gp_local`: largest batch. |
| `--gp-local-sweep-images <N>` | int | 0 | `gp_local`: bands with at most `N` interior images measure all of them each round. |
| `--gp-local-jacobi <bool>` | bool | false | `gp_local`: scale the local block of the band step by the inverse diagonal of the baseline Hessian. |
| `--gp-local-grow-radius <angstrom>` | float | 3 | `gp_local`: neighbour radius of the shell that moves with the local atoms in the local phase; three stalled relaxation rounds widen it by the same amount, twice at most. 0 keeps the phase set to the local atoms. |
| `--gp-local-safeguard <bool>` | bool | true | `gp_local`: halve a band step that raises the largest surrogate force by more than half. |
| `--gp-local-keep-memory <bool>` | bool | true | `gp_local`: keep the band quasi-Newton memory across outer iterations until the models are refitted. |
| `--gp-local-phase <bool>` | bool | true | `gp_local`: once the substrate force of a round is under the round tolerance, hold the far atoms still and finish the local atoms on the pairs that touch them alone. |
| `--gp-local-cycles <N>` | int | 2 | `gp_local`: substrate-step and local-polish cycles per outer iteration. |
| `--gp-local-far-refresh <angstrom>` | float | 0.05 | `gp_local`: image displacement that refreshes its substrate Hessian. |
| `--gp-local-residual <bool>` | bool | true | `gp_local`: add the local GP residual on top of the baseline. |
| `--gp-local-sweep <bool>` | bool | false | `gp_local`: measure every image after each relaxation instead of the worst image only. |
| `--gp-map-warm-start <bool>` | bool | false | Transplant the previous MAP fit's curvature record (its accepted steps as pairs) into the next fit, taken when the move it proposes for the new gradient stays within `--gp-initial-log-move` and the decrease it claims stays within one nat per parameter, and dropped when measured rows contradict the posterior (one nat of evidence). `false`, the default, opens each fit afresh at the previous optimum with the cold opening step. |
| `--gp-anneal-stage <bool>` | bool | see description | Anneal box-ensemble stage before the local hyperparameter fit. A build without the anneal subproject refuses `true`; the startup line `[startup] anneal stage=...` says which build this is. |
| `--gp-anneal-budget N` | int | see description | Work units of the stage (0 = what the last local fit spent) |
| `--gp-anneal-replicas N` | int | see description | Chains of the anneal stage (4) |
| `--gp-anneal-every N` | int | see description | Run the stage on every N-th full fit (0 = on the first and on evidence against the surrogate) |
| `--gp-variance-subset N` | int | see description | Posterior variances conditioned on the nearest N training configurations only (0 = the full solve) |
| `--gp-fps-history N` | int | 10 (the canonical gprd value) | Rows the hyperparameter optimizer fits on: the farthest-point subset of N rows plus the latest points when the training set is larger. 0 fits every row. Default 10 (the canonical gprd value). |
| `--gp-ls-seed-chemical-floor <bool>` | bool | false | Floor each pair type's length-scale seed and MAP anchor at the covalent descriptor scale 1/r_bond; the measured spread of a barely moving pair otherwise seeds at ~0.003 A^-1. Default false. |
| `--gp-subset-failure-escalation <bool>` | bool | true | Refit on every retained row after a hyperparameter fit on the farthest-point subset fails to converge. false keeps the subset estimator and escalates only when its objective is not evaluable. Default true. |
| `--gp-skip-unchanged-subset-fit <bool>` | bool | false | Skip the hyperparameter fit when an append leaves the fit subset and theta as the last converged fit left them. Default false. |
| `--gp-evidence-refit-trigger <bool>` | bool | false | Refit on the contradiction evidence accumulated by acquired rows (one nat) instead of on every row whose posterior spread exceeds the convergence tolerance. Active-posterior refits only. Default false. |
| `--gp-fit-step-stop <bool>` | bool | true | Under the auto stationarity skip, end each hyperparameter fit when its step falls below the skip test's scale (tolerance times one plus the parameter norm). false keeps the optimizers' own tolerances. Default true. |
| `--gp-robust-nu <nu>` | int | 0 | Student-t degrees of freedom of the robust row model: each training configuration is a Gaussian scale mixture fitted by one EM sweep per full-data rebuild, so a row the model cannot explain (an oracle wall or hole, a clashing seed) carries the extra noise its own leave-one-geometry-out misfit prescribes. 0 keeps the Gaussian likelihood. Default 0. |
| `--gp-manifold-chart <bool>` | bool | false preserves the Cartesian pair kernel and its chemical length scales | Attach a molecular internal-coordinate chart to the classic global covariance. Default false preserves the Cartesian pair kernel and its chemical length scales. |
| `--gp-environment-types <file>` | path | see description | Fixed atom environment types: one index, atomic number, and type per row. Preserves atomic numbers and selects the Cartesian pair kernel. |
| `--gp-active-posterior <bool>` | bool | false | Fit active corrections to the retained full GP when minimum-mode predictions remain trusted. Default false. |
| `--gp-environment-residuals <bool>` | bool | false | Enable active corrections and compare pair, SOAP and pair+SOAP using conditional NLML and whole-geometry LOO. Requires featomic. Default false. |
| `--gp-atomic-environments <bool>` | bool | false | Fit the variational atomic-environment model, retaining all energies and moving-atom forces. Requires featomic. See {doc}`atomic environments <atomic_environments>`. |
| `--gp-prior-mean-statistic <mean\|max>` | string | mean | Statistic of the residual training energies the GP reverts to away from its data. mean lets a surrogate relaxation find lower energy along every coordinate the rows never varied; max makes such extrapolation uphill so the band relaxes where the data supports it. Default mean. |
| `--gp-additive-pair-residuals <bool>` | bool | false | Compare an additive two-body correction (one squared exponential per pair type on the inverse distance, summed over pairs) alone and on top of the pair correction in every active refit. One measured row then moves every pair of its type. Default false. |
| `--gp-ff-prior-mean <bool>` | bool | false | Use a Morse force-field prior mean for the GP. |
| `--gp-population-prior FILE` | path | unset | Population prior table of log length scales per element pair. |
| `--gp-reactive-types <bool>` | bool | true | Give atoms whose covalent bond set differs between reactant and product their own reactive atom type, so reactive pairs learn their own length scales while spectator pairs keep theirs. |

## Trust / certificates

`--trust-metric` lives under "GP model" above.

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--use-adaptive-trust <bool>` | bool | false | Enable the adaptive trust-radius controller. Off by default: on the hardest Baker probe, the adaptive controller strangled the inner relaxation to 1-2 GP steps per round (112 vs 29 oracle calls at the same barrier). |
| `--rho-trust <bool>` | bool | false | Log the rho-trust (CGT agreement) radius alongside the trust radius. |
| `--trust-radius <r>` | double | 0.5 | Fixed trust radius (used unless adaptive trust is enabled). |
| `--trust-adaptive-A <A>` | double | 1.3 | Adaptive trust radius growth factor. |
| `--trust-adaptive-floor <f>` | double | 0.25 | Adaptive trust radius floor. |
| `--trust-t-min <t>` | double | 0.15 | Minimum trust radius. |
| `--trust-delta-explore <d>` | double | 0.35 | Exploration delta for the trust controller. |
| `--trust-half-life N` | int | 50 | Trust radius decay half-life in outer iterations. |
| `--trust-ratio-at-limit <r>` | double | 0.4 | Trust ratio threshold at the radius limit. |
| `--inner-unc-relative <r>` | double | 0.0 | Relative variance halt threshold for inner relaxation. Off by default: it broke 112 of 136 inner relaxations on the hardest Baker cell, which converges without it. |
| `--unc-convergence <u>` | double | -1.0 | Uncertainty convergence override; negative keeps the engine default. |
| `--ucb-kappa <k>` | double | -1.0 | UCB acquisition kappa override; negative keeps the engine default. |
| `--use-triplet <bool>` | tri-state | unset | Triplet-kernel override; unset keeps the engine default. |
| `--dimer-use-global-gp <bool>` | tri-state | unset | Force the dimer burst to use the global GP instead of a local one; unset keeps the engine default. |
| `--gp-hutch-probes N` | int | -1 | Hutchinson stochastic trace-estimator probe count; negative keeps the engine default. |
| `--inner-conv-tol <tol>` | double | -1.0 | Inner relaxation convergence tolerance override; negative keeps the engine default. |
| `--gp-tol-divisor <d>` | double | -1.0 | Divisor applied to the GP convergence tolerance; negative keeps the engine default. |
| `--num-bigiter-initparam N` | int | -1 | Outer-iteration count before reinitializing hyperparameters; negative keeps the engine default. |
| `--use-prune <bool>` / `--no-prune` | bool | false | Enable training-point pruning (opt-in). |
| `--variance-accept-tau <tau>` | double | 0.0 | Absolute variance-acceptance threshold. |
| `--variance-accept-tau-relative <tau>` | double | -1.0 | Relative variance-acceptance threshold; negative keeps the `OCINEBConfig` default. |
| `--imspe-refit-skip-relative-tol <tol>` | double | 0.0 | Skip an IMSPE-triggered refit below this relative tolerance. |
| `--band-certificate-force-scale <eV/A>` | double | 0.0 | Additional measured path-force threshold. A positive value requires neighbouring images to satisfy it even in CI-only mode; non-positive disables that additional requirement. |
| `--band-midpoint-certificate <bool>` | bool | false | Require relaxed segment midpoints to lie below the climbing image, using additional oracle measurements when needed. |
| `--ci-index-certificate <bool>` | bool | false | Measure true-PES curvatures at the converged climbing image and require a verified first-order saddle. |
| `--force-stop-certificate <bool>` | bool | false | Certify the stopped climbing image: once its true force is under tolerance, measure one Cartesian stencil, accept a first-order saddle and leave a higher-order point along its extra negative mode. With false the search returns at the force stop and the index is a separate validation. `--oracle-stencil` implies true. |
| `--band-leak-bound <bool>` | bool | false | Require the measured chord-discretization leak to meet the force tolerance. |
| `--irc-certificate <bool>` | bool | true | Walk both ways from the converged saddle. The distance keeps the file's atom labels. Different endpoint bond graphs are decided by the graph of each force-converged end; identical graphs print `graph=na` and the balls decide; an unresolved separation prints `ball=na`. The run writes `irc_certificate.txt` (saddle, mode, both ends, energies, forces, steps). Off prints `ball=skipped graph=skipped` and does not run the walk. |
| `--irc-saddle-hessian <measured\|model>` | enum | `measured` | Saddle step of the IRC certificate. `measured` (default) builds the Cartesian central-difference Hessian; on a cell whose search did not store that stencil it reports the vibrational index, including `first_order`. `model` uses the fitted mean Hessian for the direction, keeps it only when the true force says it is downhill, and labels the index as not measured. TOML key `[band] irc_saddle_hessian`. |
| `--band-refinements N` | int | 0 | Maximum band refinement rounds after the first certified band (`band_refinement_max`); 0 disables refinement. |
| `--first-attempt-wall-seconds <s>` | double | 0.0 | Wall-clock budget for the first attempt before the driver gives up on it (`first_attempt_wall_seconds`); 0 means no budget. |
| `--ci-stencil-step ANGSTROM` | float | see description | Central-difference step of the climbing-image index certificate (0.01, the validation stencil's) |

## Oracle / potential

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--potential <name>` | string | `lj` | Select a native rgpot backend or an engine plugin. `--list-potentials` lists the names, aliases and build requirements for this binary. |
| `--list-potentials` | flag | off | Print backend availability without loading a model or reading a geometry. |
| `--potential-config <file>` | path | none | Unpacked Cap'n Proto `PotentialConfig` from the canonical rgpot schema. Its arm must match the selected backend. Explicit model, device, task, charge and spin options override the matching fields. |
| `--lammps-params <file>` | path | none | Parameters file for `--potential lammps`. One directive per line: `units`, `atom_style`, `pair_style`, `pair_coeff` (repeatable), `type` (atomic number, repeatable, in LAMMPS type order), `mass` (amu, repeatable, or omitted), `boundary`, `newton_pair`. `pair_style` and `pair_coeff` values are the arguments of those LAMMPS calls, without the command name. `examples/lammps/lj-cut.params` is the three-atom lj/cut barrier. |
| `--model <path.pt2>` | path | none | Model path; required for `--potential metatomic` (TorchScript `.pt`) and `--potential uma`/`omol` (AOTI `.pt2` UmaPot). Build with `-Duse_rgpot_uma=true` (or `-Duse_rgpot_metatomic=true`); without it the binary reports `--potential uma/omol requires rgpot UmaPot (-DRGPOT_HAS_UMA)`. Combined with `-Duse_openblas=true`, meson static-includes `libopenblas.a`, hides `cblas_*`, and drops campaign `libira.so`'s `DT_NEEDED libopenblas.so.0` so torch AOTI keeps `cblas_sgemm_batch` (shared `libopenblas` SIGSEGVs at 0x160 in `inner_small_matrix_thread` on the first UmaPot force). |
| `--oracle-path <engine\|direct>` | enum | engine for UMA, else `direct` | `engine` loads the potential's rgpot engine plugin (the versioned `rgpot_engine_*` C table) with `dlopen`, one handle per rank. `direct` evaluates the backend compiled into the binary and stays selectable for one release. Unset, a potential with a generic engine (`uma`, `omol`, `cpmd`, `cp2k`, `lammps`) takes the engine path and every other potential takes `direct`; an explicit value is always honoured, and a missing engine library is an error, never a fall back to `direct`. Both drivers print `[startup] oracle path=engine\|direct potential=<name> reason="..."` on rank 0 and record `oracle.path` in the tracking run; the engine path also prints `[startup] engine library=... abi=... arm=... model=... sha256=...` and records `engine.*`. Needs Cap'n Proto. `uma`/`omol` map to `libuma_engine.so` (`UmaParams` from `--model`, `--task-name`, `--device`, `--uma-charge`, `--uma-spin`). `cp2k` maps to `libcp2k_engine.so` (`CP2KParams`: PBE, DZVP-MOLOPT-SR-GTH, GTH-PBE, 650/70 Ry, UKS, OT, from `--cp2k-eps-scf` and `--cp2k-max-scf`, or the `cp2k` arm of `--potential-config`), which dlopens the libcp2k shim `libcp2kc_rgpot.so` named by `CP2KC_LIBRARY` or `RGPOT_CP2K_ENGINE`; CP2K reads its basis and pseudopotential files from `CP2K_DATA_DIR`. `metatomic` (raw model only: rotation averaging, probes, uncertainty and the determinism policy stay on `direct`), `xtb`/`gfn2`/`gfnff`, `lj`, `cuh2`, `mopac` have registry entries that need an engine library through `--potential-library`. |
| `--potential-library <path>` | path | none | Engine library to load instead of the potential name's default (engine path). |
| `--engine-dir <dir>` | path | none | Directory holding the default engine library (engine path). Without it the library is looked for, in order, in `$RGPOT_ENGINE_PATH` (colon separated), `<exe dir>/../lib`, `<exe dir>/../lib64`, `<exe dir>`, and `<exe dir>/subprojects/rgpot/CppCore/rgpot/<Backend>` (a development build tree, e.g. `UmaPot`), then the loader's search path (rpath, `LD_LIBRARY_PATH`). When none holds it, the error names every place searched. |
| `--device <dev>` | string | `cpu` | Metatomic or UMA execution device, `cpu` or `cuda`. |
| `--task-name <name>` | string | `omol` | UMA task head. |
| `--uma-charge N` | int | 0 | UMA total charge. |
| `--uma-spin N` | int | 1 | UMA spin multiplicity. |
| `--cpmd-scf-max-iter N` | int | 400 | SCF steps one CPMD force call may spend; a call that reaches it fails and the search rejects the geometry. |
| `--cpmd-scf-convergence TOL` | double | 1e-5 | CPMD `CONVERGENCE ORBITALS` criterion. |
| `--cp2k-max-scf N` | int | 30 | Inner `&SCF MAX_SCF` of the default `cp2k` deck, per OT cycle inside 10 `&OUTER_SCF` cycles; a call that ends unconverged fails and the search rejects the geometry. |
| `--cp2k-eps-scf TOL` | double | 1e-9 | CP2K `EPS_SCF` of the default `cp2k` deck. |
| `--metatomic-rotations N` | long | 0 | SO(3) rotational averaging count for metatomic predictions. |
| `--metatomic-lebedev N` | int | 0 | Opt-in Lebedev-Laikov node set for SO(3) averaging: `0` (off), `6`, `14`, or `26`. Default `0` leaves the rotation-count path unchanged. |
| `--oracle-ira-align <bool>` | bool | false | Rigid IRA alignment of each geometry onto the reactant immediately before the oracle energy evaluation. Default false, so a rotated geometry is evaluated unchanged. |
| `--metatomic-so3-probe <bool>` | bool | false | Probe SO(3) sensitivity instead of applying the averaging policy. |
| `--metatomic-deterministic <bool>` | bool | false | Force deterministic torch execution. |
| `--metatomic-so3-policy <policy>` | enum | `adaptive` | One of `raw`, `adaptive`, `always`. Invalid values exit with an error. |
| `--metatomic-uncertainty <eV>` | double | 1.0 | Per-atom energy-uncertainty threshold requested from the model's own uncertainty head, when available; the reported mean feeds the oracle noise RMS used for model-noise-floor certification. |
| `--max-wall-seconds S` | double | 0.0 | Independent-restart wall-clock budget; 0 disables restarts (single attempt). An unconverged run that ends with budget remaining restarts the whole search (fresh session, fresh GP, shifted acquisition seeds). |
| `--nwchem-basis <name>` | string | `sto-3g` | NWChem Gaussian basis set. |
| `--nwchem-theory <name>` | string | `scf` | Theory: `scf`, `dft`, or an XC alias (`b3lyp`, `blyp`, `pbe0`, `pbe`, ...). DFT paths emit a raw `dft` input block with `iterations 200`. |
| `--nwchem-scf-type <name>` | string | `rhf` | For HF: `rhf`/`uhf`/`rohf`. For DFT: put the XC name here (e.g. `b3lyp`), **not** `uhf`; open shell is `--nwchem-multiplicity`. When theory is DFT and this is still an HF token while `--nwchem-dft-xc` is set, XC is promoted into scf-type. |
| `--nwchem-dft-xc <name>` | string | none | DFT XC functional (e.g. `b3lyp`). Promoted into scf-type when scf-type is still `rhf`/`uhf`/`rohf`; with theory still `scf`, theory is promoted to `dft`. |
| `--nwchem-dft-energy-convergence <tol>` | double | 0.0 | Optional DFT energy convergence in Hartree; 0 keeps the NWChem default. |
| `--nwchem-charge N` | int | 0 | Total molecular charge. |
| `--nwchem-multiplicity N` | int | 1 | Spin multiplicity `2S+1` (use `2` for doublets). Open shell is multiplicity, not scf-type `uhf`; `mult>1` adds `odft` to the DFT block. |
| `--mopac-charge N` | int | 0 | Net charge for --potential mopac. Default 0. |
| `--mopac-spin N` | int | 0 | OpenMOPAC spin excitations (not multiplicity). Default 0. |
| `--mopac-model N` | int | 4 (AM1) | OpenMOPAC model index. Default 4 (AM1). |

### Shared oracle configuration

Both executables use Argum for their common potential options.
Run `gprn --list-potentials` or `gprd --list-potentials` to see which backends were compiled.
A compiled frontend can still require an external calculator library or a model file.

The run configuration carries the canonical rgpot `PotentialConfig`.
For example, a GP band calculation with the platinum Morse potential can use:

```toml
[run]
reactant = "reactant.con"
product = "product.con"

[oracle]
potential = "morse"

[oracle.parameters.morse]
de = 0.7102
a = 1.6047
re = 2.897
cutoff = 9.5
```

`gprn --config platinum.toml` translates these settings into the run's Cap'n Proto message.
Unknown parameter names, invalid types and multiple backend arms are errors.
Geometry and species remain in the CON files.

Both executables also accept the backend message directly:

```sh
printf '%s\n' '(morse = (de = 0.7102, a = 1.6047, re = 2.897, cutoff = 9.5))' | \
  capnp encode subprojects/rgpot/CppCore/rgpot/rpc/Potentials.capnp PotentialConfig > platinum.bin
gprd --pos start.con --potential morse --potential-config platinum.bin
```

This uses the schema's standard binary representation.
The same setting message supplies an engine's native parameter arm when that engine accepts it.
Dimer search parameters retain their existing `--config` format.

Native selection includes `lj`, `lj_cluster`, `morse`, `zbl`, `cuh2`, the Fortran potentials, xTB, tblite, D3, D4, expressions, MOPAC, NWChem, CPMD, Skala, UMA and metatomic when compiled.
D3 and D4 are dispersion corrections; use them as terms of a suitable total potential.
Morse uses an energy shift at its cutoff; `lj_cluster` removes periodic wrapping but keeps rgpot's shifted cutoff convention.
Benchmark inputs must use the same convention.

**NWChem notes (gprd and gprn):** dual-RRR (`--gp-hssvd-dual-lapack-rrr`) is forced off for `--potential nwchem` because `libnwchemc` exports LAPACK symbols that clash with the dual-RRR path.
The engine is `dlopen`'d with `RTLD_LOCAL|RTLD_DEEPBIND` so those symbols do not become the process-global `dpotf2` used by ScaLAPACK Cholesky during GP hyperparameter optimization.
Oracle failures throw into the CLI and exit with code 2 (not SIGABRT).
After a successful NWChem run, MPI is finalized only if it is still active (avoids OpenMPI exit code 14 when the engine already finalized).

## Runtime

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--kernel-threads <N>` | int | 1 | Independent kernel-block threads per MPI rank. Requires linalg-threads 1. Default 1. |
| `--environment-gpu-library <PATH>` | path | see description | stdpar GPU library for environment GP fitting and prediction. |
| `--training-product-library <PATH\|scheme2:ENGINE>` | string | native products | {doc}`Scheme II matrix products <training_products>` for Cholesky and HS-SVD training: a GPU library path or `scheme2:fp64` / `scheme2:int8` for the CPU engines, with optional engine settings. |
| `--linalg-threads <N>` | int | 1 | Dense linear-algebra threads (Eigen, OpenBLAS, OpenMP). |
| `--linalg-mode <reproducible\|library>` | string | `reproducible` | Distributed factorization. `reproducible` factors, solves and inverts with the tile-ordered kernels at one BLAS thread per tile product, so a run gives the same bits at every rank and `--linalg-threads` count. `library` calls the ScaLAPACK (or SLATE) routines with the BLAS threaded at `--linalg-threads`; its rounding depends on the process grid. The startup line `[startup] linalg mode=... threads=...` reports the selection. |
| `--oracle-batch-chunk <K>` | int | 0 | Oracle points per batch chunk shared out over the MPI ranks. `0` shares the points of a step out one by one and evaluates every point a rank owns in one call through the potential's batch surface; `K` cuts a step into contiguous chunks of `K` points, one call each, so an engine whose batched forward depends on the batch composition (a UMA band package traced at a fixed batch size) returns the same values at every rank count once `K` is that batch size. |

## Output / report

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--output <path.h5>` | path | `gpr_neb_out.h5` | HDF5 output path. |
| `--write-con <neb.con>` | path | none | Write a multi-frame readcon spec-v2 file with per-image energy and `neb_band`/`neb_bead` metadata. |
| `--con-output <neb.con>` | path | none | Same file as `--write-con`. |
| `--oracle-stencil <path>` | path | `oracle-stencil.json` beside the output path | After convergence, measure the saddle and every positive and negative Cartesian displacement once across MPI ranks. Write measured energies, gradients, species, cell, physical call count, and measurement wall time to JSON. A force-stop stencil already measured by the search is written to that default when the flag is omitted. The writer creates missing parent directories. An incomplete stencil or failed write returns a nonzero exit status. The dimer driver uses the same default beside its position file. |
| `--oracle-stencil-step <Angstrom>` | float | 0.01 | Finite positive displacement for the independent Cartesian validation stencil. |
| `--trace-band-history <bool>` / `--no-trace-band-history` | bool | false | Record a per-outer-iteration band trace (energies, per-image posterior variance, hyperparameters) into the HDF5 `/trace` group and, when `--write-con` is also given, into the con-v2 trace file. |
| `--trace-con <neb_trace.con>` | path | none | Trace output path when `--trace-band-history` is set. |
| `--gp-report-level N` | int | 0 | GP fit reporting verbosity: 0 quiet, 1 warnings, 2 fit summaries, 3 deep internals. |
| `--profile-predict-mean <bool>` | bool | false | Time-split the mean prediction path. |
| `--profile-energy-split <bool>` | bool | false | Time-split the energy prediction path. |
| `--profile-gradient-split <bool>` | bool | false | Time-split the gradient prediction path. |
| `--mlflow-store DIR` | path | unset | Write the run to an MLflow file store (`mlruns`) directly from this process. |
| `--mlflow-tracking-uri URI` | string | unset | Stream the run to a running MLflow tracking server (`http://host:port`). |
| `--mlflow-experiment NAME` | string | unset | MLflow experiment name. |
| `--mlflow-run-name NAME` | string | unset | MLflow run name. |
| `--mlflow-tag KEY=VALUE` | string | none | MLflow run tag; repeatable. |
| `--mlflow-timeout-seconds SECONDS` | float | 10 | Timeout per MLflow REST request. |

Both `gprn` and `gprd` accept `--oracle-stencil` and `--oracle-stencil-step`.
The Cartesian stencil contains `6*N + 1` independent oracle measurements for `N` atoms.
In `gprn`, its calls contribute to `Oracle calls (with validation)` and are excluded from `Oracle calls (to convergence)`.
In `gprd`, the `Cartesian validation stencil` line reports validation calls and wall time separately from `Oracle calls (dimer total)`.
Each driver uses the same potential instance and assigns each stencil position to one MPI rank.
The native index certificate uses its own projected displacement stencil.
The JSON retains unprojected gradients in eV/Angstrom so `scripts/validate_saddle.py::analyze_saddle` can apply its Cartesian finite differences, mass weighting, and rigid-mode projection through `scripts/oracle_stencil.py::OracleStencilCalculator`.

For a stencil written to `oracle-stencil.json`, generate the frequency report without loading the oracle model or making additional potential evaluations:

```sh
python scripts/validate_saddle.py --oracle-stencil oracle-stencil.json --json validation.json
```

The report includes the imaginary-mode count, forces, frequencies, artifact checksum, original measurement count, and additional oracle calls (zero).
The stencil supplies the geometry, element identities, and cell.
If `--geometry` is also supplied, it must match those measurements.
Use the same `--displacement` as `--oracle-stencil-step` when changing the 0.01 Angstrom default.
Basin descents with `--irc-step` require a live model because they request positions outside the measured stencil.
