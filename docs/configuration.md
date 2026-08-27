# Configuration precedence

`gprn` takes its configuration from two sources: CLI flags (see
[cli_reference.md](cli_reference.md)) and an optional Cap'n Proto binary
config file passed via `--config`.

## capnp config, then CLI flags

`--config params.bin` loads a `gpr::schema::InputParameters` message and, for
the fields it covers, **overwrites the CLI values**. This is implemented in
`managers/io/CapnProtoNebLoader.cpp` (`loadNebConfigFromCapnp`,
`loadOciMmfConfigFromCapnp`) and applied in `main_neb.cpp` right after the
CLI flags are mapped onto `GPNEBConfig`/`OCINEBConfig`.

The capnp message covers, when present:

- **NebParams** (driver knobs): mode, acquisition, converged force, max
  iterations, max inner iterations, spring constant and floor, geometric
  spring, climbing image and its CI-activation tolerance/factor, IDPP/SIDPP
  and their alpha/geodesic settings, geodesic image prior, three-phase
  picker, seed-full-chain, OIE evals, per-image min-train/knn, IMSPE
  refit-skip tolerance, theta-shift-skip tolerance/auto, GP warm-start max
  iterations, scale-free trust and tau, reparam period/tolerance, eOn inner
  mode.
- **NebLbfgs**: max move, memory, inverse curvature, finite-difference step,
  auto-scale, angle reset, distance reset, sketch history/seed/H0
  rank/H0 eps.
- **NebTrust**: trust metric, adaptive-trust toggle, trust radius, adaptive
  A, adaptive floor, t-min, delta-explore, half-life, ratio-at-limit.
- **NebMmf**: use-mmf, dest-minmode-dimer, trigger force/factor, max steps,
  angle tolerance, max phases, max inner iterations, max rotation
  iterations, eval-image1, perturb distance, keep-improving, IMSPE soft
  threshold.
- **HsSvd** (shared GP-conditioning block): use-solver, principled nugget,
  kappa max.
- **Optimizer.LengthScalePriors**: the length-scale prior toggle
  (`--ls-prior`).

Fields the capnp message does **not** carry stay on the CLI even when
`--config` is given: the endpoint paths (`--reactant`/`--product`), the
oracle/potential selection (`--potential`, `--model`, `--device`, and every
`--metatomic-*`/`--nwchem-*` flag), `--nimages`, the GP profile and
uncertainty-mode selections (`--gp-model-profile`, `--gp-zbl-prior-mean`,
`--gp-learn-noise`, `--uncertainty-mode`, `--hyperparameter-mode`,
`--hyperparameter-objective`, the `--use-psis-*`/`--use-delta-method`/
`--rff-features` flags), the HS-SVD dual-solver tuning flags beyond
`--gp-hssvd`/`--principled-nugget`/`--kappa-max`, the ScaLAPACK and
profiling flags, `--seed`, `--max-wall-seconds`, the trust-engine sentinel
overrides (`--unc-convergence`, `--ucb-kappa`, `--use-triplet`,
`--dimer-use-global-gp`, `--gp-hutch-probes`, `--inner-conv-tol`,
`--gp-tol-divisor`, `--num-bigiter-initparam`), `--use-prune`, the
variance-accept-tau flags, `--rho-trust`, `--inner-unc-relative`, and the
output/report flags (`--output`, `--write-con`, `--trace-*`,
`--gp-report-level`).

`--config` requires a build with `use_capnp=true`. Without it, passing
`--config` prints `--config requires a build with use_capnp=true` and exits
with status 1.

## No environment-variable configuration of gprn's behavior

Grepping the repository (excluding vendored `subprojects/`, the pixi
environment trees, and build directories) for `getenv` finds exactly one
call in production, non-test source: `linalg/CusolverEigh.cpp` reads
`GPR_CUSOLVER_EIGH_VERBOSE` to toggle stderr diagnostics from the cuSOLVER
eigensolve path. It only changes logging, never a result.

`gpr/neb/GPNEB.h` documents the removal: every GP-conditioning env toggle
that used to exist on the model layer (`GPR_PC`, `GPR_NO_COND_CAP`,
`GPR_INTERNAL_TRUST`, and the ad-hoc stderr trace dumps, plus
`GPR_SCALEFREE_TRUST`, `GPR_SCALEFREE_TAU`, `GPR_LS_PRIOR`,
`GPR_PRINCIPLED_NUGGET`, `GPR_KAPPA_MAX`) is gone, replaced by the
corresponding CLI flags (`--scalefree-trust`, `--scalefree-tau`,
`--ls-prior`, `--principled-nugget`, `--kappa-max`, and so on).

Two test files also call `getenv`, but only to parametrize test runs, not
`gprn` itself: `tests/gpr/neb/OuterIterCompositionTraceTest.cpp` reads
`GPR_REGEN_GOLDEN` to decide whether to regenerate that test's golden file,
and `tests/gpr/ScalapackScalingTest.cpp` reads environment variables
(including `GPR_UNCERTAINTY_MODE`) to configure a benchmark-style scaling
test. Neither affects the `gprn` binary or any other production code path.

`thirdparty/argum.h` (the vendored CLI argument-parsing library) also calls
`getenv` for terminal color/width detection (`NO_COLOR`, `FORCE_COLOR`,
`COLUMNS`, and similar); that is generic CLI-formatting behavior, not
`gpr_optim` configuration.

## Precedence summary

1. `CliArgs` defaults (the field initializers in `main_neb.cpp`).
2. CLI flags, applied over the defaults.
3. `--config` (capnp), applied over the CLI flags, for the fields listed
   above.

There is no fourth layer: no environment variable changes gprn's NEB or GP
behavior.
