# Configuration files

This page is written by hand; the key and flag tables it points to are generated.
{doc}`/reference/config_keys` lists every TOML key, with its type, flag, default and meaning, from `managers/io/TomlConfigLoader.cpp` and `schema/params.capnp`.
The {doc}`gprn command-line reference </reference/cli_reference_gprn>` lists every flag.
For a first run without a file, follow the {doc}`gprn tutorial </tutorials/gprn_lj_pentamer>`.

## Choosing a file

`gprn` reads a file given with `--config PATH` or `--config=PATH`.
A path that ends in `.toml` (the suffix is case insensitive) selects the TOML reader.
Any other path is read as a binary Cap'n Proto message of type `gpr::schema::InputParameters`.
Both readers need a build with `-Duse_capnp=true`; the default of that option is `false`.
Without it, `gprn` prints `--config requires a build with use_capnp=true` and exits with status 1.
A file that cannot be read or that holds an unknown key, an unknown enum name or a value of the wrong type stops `gprn` with `--config PATH: ` followed by the reason, and exit status 1.
Unknown-key errors list the full key path, nearby spellings and the valid keys in that table.
For forward-compatibility probes only, `GPR_TOML_ALLOW_UNKNOWN_KEYS=true` (or `1`, `yes`, `on`) demotes unknown keys to warnings and ignores them.
Leave it unset in production so misspelled keys fail fast.

`gprd --config FILE` is a different mechanism.
It reads a binary Cap'n Proto parameter file in a build with `use_capnp=true`, and a text parameter file of `key = value` lines (read by `FileManager::readInputFile`) in a build without it.
It has no TOML reader, and a `.bin` path in a build without `use_capnp` exits with status 1.

## TOML files

The loader writes the file into the same Cap'n Proto message that a binary file uses, then copies the fields onto the command-line settings of `gprn` before it reads `argv`.
A flag on the command line therefore replaces the file value wherever `--config` appears in the command.

A key that the file leaves out takes the schema default of its field, and the copy overwrites the flag default with it.
For most keys the two are equal.
The exceptions are the following; each is stated in the Meaning column of {doc}`/reference/config_keys`.

- `[gp] hyperparameter_mode` and `hyperparameter_objective` are copied only when the key is present, so an absent key leaves the flag unset.
  Writing `inla` or `nlml` selects that value even though it equals the schema default.
  An unset mode follows the model profile, as for the flag; see `--hyperparameter-mode` in the {doc}`gprn reference </reference/cli_reference_gprn>`.
- `[oracle.metatomic] uncertainty_threshold` and `--metatomic-uncertainty` both default to `1.0`.
- `[linalg] threads` is copied only when it is positive, so an absent key leaves the flag default `1`.
- The six `[gp]` initialization keys in the next table are applied only when present.

For example, save this as `run.toml`.
The two `.con` paths name the reactant and product geometries of the band:

```toml :file run.toml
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

With a `gprn` built with `-Duse_readcon=true` and `-Duse_capnp=true`, run:

```sh :needs-option use_capnp
cp examples/lj-pentamer/reactant.con examples/lj-pentamer/product.con .
builddir/gprn --config run.toml --nimages 5
```

This runs five intermediate images and takes the remaining values from the file.
Add `--dump-cli-args` to print the command-line settings after the file and the explicit flags are applied, without starting a search.
Add `--print-resolved-config` to print the resolved unified binary configuration to stdout.
Only flags explicitly supplied on the command line override values from the input configuration.
Both dumps and the run read the same resolved settings, so the values they print are the values a run uses.
Redirect it to a file and re-read it verbatim:

```sh :needs-option use_capnp
builddir/gprn --config run.toml --print-resolved-config > resolved.bin
builddir/gprn --config resolved.bin --dump-cli-args
```

The TOML reader accepts the tables `[run]`, `[band]`, `[band.lbfgs]`, `[band.mmf]`, `[gp]`, `[gp.hssvd]`, `[uncertainty]`, `[acquisition]`, `[trust]`, `[oracle]`, `[oracle.metatomic]` and `[linalg]`.
Trace settings belong to `[run]`.
`[oracle.parameters]` carries an rgpot `PotentialConfig`, and `--potential-config FILE` replaces it.
The loader rejects any other key, in these tables or at the top level.
`schema/toml-config.schema.json` is the machine-readable JSON Schema generated
from the same loader + Cap'n Proto sources (`python scripts/gen_toml_json_schema.py --write`).
The schema is not stricter than the TOML loader: it accepts the same value
domains, including case-insensitive `oracle.metatomic.so3_policy`.

These `[gp]` keys set the GP initialization.
Each is applied only when the file supplies it, and an explicit zero counts as supplied:

| TOML key | GP initialization field | Value without the key |
| --- | --- | --- |
| `gp_sigma2` | Covariance noise variance | `1e-4` |
| `jitter_sigma2` | Diagonal jitter | `1e-4` |
| `noise_sigma2` | Likelihood noise variance | `1e-4` |
| `max_iter` | Hyperparameter optimizer iteration limit | `400` |
| `tol_func` | Hyperparameter optimizer function tolerance | `--gp-opt-tol` (`1e-3`) |
| `tol_sol` | Hyperparameter optimizer solution tolerance | `--gp-opt-tol` (`1e-3`) |

An explicit `--gp-opt-tol` replaces both file tolerances.
In `hyperparameter_objective`, `local-loo` and `local_loo` select the local leave-one-out objective.

## Binary files

`--config params.bin` loads a `gpr::schema::InputParameters` message, the format `--print-resolved-config` writes.
`gprn` treats it exactly like a TOML file: before it reads the other flags it copies every field the TOML reader can set into the command-line settings, run setup included (the endpoint paths, `--nimages`, `--seed`, the potential and model selection, the uncertainty and hyperparameter selections and the `PotentialConfig` message).
Explicit flags then override those values, and the run uses the result without reading the file again.
A field the message does not set takes its schema default, as a key missing from a TOML file does.

The variance arm is one choice: when a file is given, an explicit `--use-psis-laplace true`, `--use-psis-deterministic true` or `--use-delta-method true` clears the other two arms that the file selected.
`--potential-config FILE` replaces the file's `PotentialConfig`.

`[gp] use_rigid_null_deflation` (`--gp-rigid-null-deflation`, default `false`) is copied with the other GP fields. When enabled on eligible free systems, it projects out rigid-motion nullspace modes before factorization; this eliminates ~4e-11 null-mode rounding drift (shifting free 2-atom LJ marginal-likelihood iterations from 28 to 33, and 38 to 49 on `max_iter=15` restarts) and makes sub-floor `sigma2=1e-28, jitter=0` free 2-atom LJ training certify. Because Marchildon-Zingg's `principled_nugget` adds a coordinate-dependent `eta * diag(K)` that couples rigid and internal subspaces, combining `use_rigid_null_deflation = true` with `principled_nugget = true` (the CLI/TOML default) is rejected; pass `principled_nugget = false` / `--principled-nugget false`. ScaLAPACK builds also reject `use_rigid_null_deflation = true`.

## Environment variables

The precedence above covers the NEB, acquisition, trust and GP model options.
Library paths and some execution and diagnostic controls use the environment instead:

- `RGSADDLE_LIBRARY` names the rgsaddle library; `--rgsaddle-library` replaces it.
- `GPR_EON_RELAX_ENGINE` names the eOn relaxation library.
- `GPR_PAIR_LOCAL_TILES`, `GPR_GRADIENT_DENSE` and `GPR_GEOM_FORCE_STREAM` select kernel assembly or contraction paths.
  `GPR_PAIR_LOCAL_TILES=0` also leaves the directional curvature on the channel-pair blocks; otherwise a covering layout, including cutoff 0, uses the pair tiles.
- `GPR_GRADIENT_CHECK`, `GPR_GRADIENT_PRINT`, `GPR_GEOM_DEBUG`, `GPR_MIDPOINT_DEBUG` and `GPR_TRAINING_AUDIT` enable checks or diagnostic output.

Record these settings when comparing performance.
The terminal variables `NO_COLOR`, `FORCE_COLOR` and `COLUMNS` are read by the command-line parser.

## Precedence summary

| File selection | Order, from lowest to highest |
| --- | --- |
| No file | Flag defaults, explicit flags |
| `--config run.toml` | Schema defaults of the file fields, TOML values, explicit flags |
| `--config params.bin` | Schema defaults of the file fields, binary values, explicit flags |

The environment variables are separate from this order.
