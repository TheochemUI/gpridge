# Configuration precedence

`gprn` accepts CLI flags (`cli_reference.md`) and an optional TOML or Cap'n Proto binary file passed via `--config`.
Both file formats require a Meson build with `use_capnp=true`.

## TOML defaults and explicit CLI options

A path ending in `.toml` selects the TOML reader; the suffix is case insensitive.
File values populate the CLI defaults.
Explicit CLI options replace those values regardless of where `--config` appears in the command.

For example, save this as `run.toml`.
The two `.con` paths identify the reactant and product geometries used for the band:

```toml
[run]
reactant = "reactant.con"
product = "product.con"
output = "neb.h5"

[oracle]
potential = "lj"

[band]
nimages = 8
converged_force = 0.05
spring_constant = 5.0

[gp]
hyperparameter_mode = "scg"
hyperparameter_objective = "nlml"
```

With `builddir/gprn` built with `use_readcon=true` and `use_capnp=true`, run:

```bash
builddir/gprn --config run.toml --nimages 5
```

This uses five intermediate images and the remaining file values.
Add `--dump-cli-args` to inspect the parsed CLI fields without starting a search.
The dump reports the CLI layer; binary overrides are applied when the run configuration is constructed.

The TOML reader maps `[run]`, `[band]`, `[band.lbfgs]`, `[band.mmf]`, `[gp]`, `[gp.hssvd]`, `[uncertainty]`, `[acquisition]`, `[trust]`, `[oracle]`, `[oracle.metatomic]` and `[linalg]` through `schema/params.capnp`.
Trace settings belong to `[run]`.
Unknown enum names and incompatible value types raise an error.
The loader reads the supported keys in those tables and rejects any other key there or at the top level.
The {doc}`TOML configuration keys <config_keys>` page lists every key with its type, gprn flag, default and meaning.

The following `[gp]` fields are applied when supplied.
Omission preserves the GP initialization value, and an explicit zero remains a supplied value:

| TOML key | GP initialization field |
| --- | --- |
| `gp_sigma2` | Covariance noise variance |
| `jitter_sigma2` | Diagonal jitter |
| `noise_sigma2` | Likelihood noise variance |
| `max_iter` | Hyperparameter optimizer iteration limit |
| `tol_func` | Hyperparameter optimizer function tolerance |
| `tol_sol` | Hyperparameter optimizer solution tolerance |

`--gp-opt-tol` overrides both file tolerances.
Omitting `hyperparameter_mode` or `hyperparameter_objective` preserves the selection made by `--gp-model-profile`.
Supplying `inla` or `nlml` explicitly selects that value even when it equals the schema default.
`local-loo` and `local_loo` select the local leave-one-out objective.

## Binary overrides for NEB and MMF controls

`--config params.bin` loads a `gpr::schema::InputParameters` message and, for the fields it covers, **overwrites the CLI values**.
This is implemented in `managers/io/CapnProtoNebLoader.cpp` (`loadNebConfigFromCapnp`, `loadOciMmfConfigFromCapnp`) and applied in `main_neb.cpp` right after the CLI flags are mapped onto `GPNEBConfig`/`OCINEBConfig`.

The binary adapter applies these fields, including their schema defaults:

- **NebParams** (driver knobs): mode, acquisition, converged force, max iterations, max inner iterations, spring constant and floor, geometric spring, climbing image and its CI-activation tolerance/factor, IDPP/SIDPP and their alpha/geodesic settings, geodesic image prior, three-phase picker, seed-full-chain, OIE evals, per-image min-train/knn, IMSPE refit-skip tolerance, theta-shift-skip tolerance/auto, scale-free trust and tau, reparam period/tolerance, eOn inner mode.
- **NebLbfgs**: max move, memory, inverse curvature, finite-difference step, auto-scale, angle reset, distance reset, sketch history/seed/H0 rank/H0 eps.
- **NebTrust**: trust metric, adaptive-trust toggle, trust radius, adaptive A, adaptive floor, t-min, delta-explore, half-life, ratio-at-limit.
- **NebMmf**: use-mmf, rg-minmode-dimer, trigger force/factor, max steps, angle tolerance, max phases, max inner iterations, max rotation iterations, eval-image1, perturb distance, keep-improving, IMSPE soft threshold.
- **HsSvd** (shared GP-conditioning block): use-solver, principled nugget, kappa max.
- **Optimizer.LengthScalePriors**: the length-scale prior toggle (`--ls-prior`).

Fields the binary adapter does **not apply** stay on the CLI even when `--config params.bin` is given: the endpoint paths (`--reactant`/`--product`), the oracle/potential selection (`--potential`, `--model`, `--device`, and every `--metatomic-*`/`--nwchem-*` flag), `--nimages`, the GP profile and uncertainty-mode selections (`--gp-model-profile`, `--gp-zbl-prior-mean`, `--gp-learn-noise`, `--uncertainty-mode`, `--hyperparameter-mode`, `--hyperparameter-objective`, the `--use-psis-*`/`--use-delta-method`/ `--rff-features` flags), the HS-SVD dual-solver tuning flags beyond `--gp-hssvd`/`--principled-nugget`/`--kappa-max`, the ScaLAPACK and profiling flags, `--seed`, `--max-wall-seconds`, the trust-engine sentinel overrides (`--unc-convergence`, `--ucb-kappa`, `--use-triplet`, `--dimer-use-global-gp`, `--gp-hutch-probes`, `--inner-conv-tol`, `--gp-tol-divisor`, `--num-bigiter-initparam`), `--use-prune`, the variance-accept-tau flags, `--rho-trust`, `--inner-unc-relative`, and the output/report flags (`--output`, `--write-con`, `--trace-*`, `--gp-report-level`).

`--config` requires a build with `use_capnp=true`.
Without it, passing `--config` prints `--config requires a build with use_capnp=true` and exits with status 1.

## Runtime and diagnostic environment variables

The file/CLI precedence above selects the documented NEB, acquisition, trust, and GP model options.
Runtime library paths and some internal execution and diagnostic controls also use the environment:

- `RGSADDLE_LIBRARY` locates the rgsaddle library; `--rgsaddle-library` overrides that path.
- `GPR_EON_RELAX_ENGINE` locates the eOn relaxation library.
- `GPR_PAIR_LOCAL_TILES`, `GPR_GRADIENT_DENSE`, and `GPR_GEOM_FORCE_STREAM` select kernel assembly or contraction paths. `GPR_PAIR_LOCAL_TILES=0` also leaves directional curvature on the channel-pair blocks; otherwise a covering layout, including cutoff 0, uses the pair tiles.
- `GPR_GRADIENT_CHECK`, `GPR_GRADIENT_PRINT`, `GPR_GEOM_DEBUG`, `GPR_MIDPOINT_DEBUG`, and `GPR_TRAINING_AUDIT` enable checks or diagnostic output.

Record these execution settings when comparing performance.
Terminal color and width variables, including `NO_COLOR`, `FORCE_COLOR`, and `COLUMNS`, are handled by the CLI parser.

## Precedence summary

| File selection | Precedence, from lowest to highest |
| --- | --- |
| No file | CLI defaults, explicit CLI options |
| `--config run.toml` | CLI/schema defaults, TOML values, explicit CLI options |
| `--config params.bin` | CLI defaults, explicit CLI options, the binary NEB/MMF subset listed above |

The runtime and diagnostic environment controls above are separate from this file/CLI precedence.
