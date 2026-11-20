# Usability audit: running a GP-accelerated search

Status: audit of `develop` at bd9c4de6, the base of this branch, with the changes that this branch makes in response.

The question is how many steps a new user needs to go from an installed package to a converged accelerated NEB or dimer search, and what stops them on the way.
Each entry point below has the shortest call that works, measured by running it, and a list of friction points.
The last two sections say what changed and what is left.

The test systems are the Lennard-Jones pentamer (`examples/lj-pentamer/`, barrier 0.6232 eV) and a Au adatom on a frozen Al(100) slab with ASE's EMT (barrier 0.344 eV).

## Python class API: `GPNEB`

Shortest working call, after the system exists:

```python :eval no :why quotes the shortest class-API call to show its friction; the system, slab and product, is not built here
images = [slab.copy() for _ in range(7)]
images[-1] = product
band = GPNEB(images, oracle=EMT(), gp=GaussianProcess(uncertainty="map"), verbose=False)
band.interpolate("idpp")
band.run(fmax=0.05, steps=100)
print(band.barrier_eV, band.max_energy_image)
```

Five statements, and the user must know three things that the call does not say.

- The band is a list with placeholder images between the endpoints. The user copies the reactant to make them, and `interpolate` fills them in.
- `gp` is a required keyword with no default. The user has to import and construct a `GaussianProcess`, and has to know that `uncertainty="map"` is a choice.
- `verbose` defaults to true and writes the C++ report, so the first run is noisy.
- The result is a set of attributes on the driver (`barrier_eV`, `max_energy_image`, `images`). `run` returns a bool. There is no object that holds the outcome, so the oracle count, the stop reason and the trained GP sit on four different objects.
- `run` defaults to `fmax=0.05` and `steps=200`, and the constructor to `acquisition="tpe"` and `model_profile=None`, which keeps the extended profile. These are the `gprn` values. A run with the paper values has to pass them.
- Only the endpoints and the highest image are measured with the oracle. The other `energies` are surrogate values, and nothing in the result says which are which.

`GPNEBSession` has the same constructor and splits the run into steps, which is useful for control and no help for a first call.

## Python class API: `GPDimer`

Shortest working call:

```python :eval no :why quotes the shortest GPDimer call to show its friction; the start geometry is not built here
dimer = GPDimer(start, oracle=EMT(), gp=GaussianProcess(), verbose=False)
converged = dimer.run()
```

- `gp` is required, as above, and `verbose` defaults to true.
- The initial dimer direction is random unless `orient` is given, and `seed` draws it. To start along the band or towards the product the user builds the array by hand.
- `run` returns a bool. The saddle is `dimer.atoms`, a copy without energy or forces. `dimer.energy_eV` is the energy relative to the first oracle call, not an absolute energy, so `energy_eV` next to a calculator value looks wrong by the start energy. Forces and curvature at the saddle were not available.
- A start at a minimum stops with `termination_reason="uncertified_force_stop"` and `converged` false. The reason is available, but nothing says that the start must be near a saddle.
- A band result cannot be passed as a start. The hand-off needs `gp` shared by hand, and the user has to find the highest image and the band tangent.
- Argument names differ from the band driver: `orient` for the dimer direction, `oracle` for the calculator in both, `climb` for the band.

## Python functions: `gp_neb`, `run_ocineb`, `gp_minimize`, `run_dimer`

These are the nanobind free functions under the classes.

- The oracle is a callable on a flat coordinate array that returns `(E, grad)`. The gradient is the negative of the ASE force, which is a trap for anyone who wraps `get_forces()`.
- Positions are flat NumPy arrays, the atom set comes from an `AtomsConfiguration`, and the configuration is a struct (`GPNEBConfig`, `OCINEBConfig`, `MinimizationConfig`) with C++ initialisers. The docstring of `GPNEBConfig` says that `max_outer_iter`, `use_idpp`, `use_sidpp`, `hyperparameter_mode` and the dual HS-SVD settings differ from the `gprn` defaults. Only the hyperparameter optimizer does: `gprn` picks rgmin L-BFGS for the extended profile when `--hyperparameter-mode` is not given, and `GPNEBConfig` keeps SCG.
- `run_dimer` takes a dictionary of 93 keys.
- There is no ASE input and no `Atoms` output. A user who has an `Atoms` object writes the bridge.

Shortest working call for `gp_minimize`: build an `AtomsConfiguration`, a `MinimizationConfig`, a gradient oracle and a flat start array, then read the C++ result.

## Command line: `gprn`

```sh :eval no :why quotes the shortest command to show its friction; the one-call and CLI pages run the working commands
gprn --reactant reactant.con --product product.con --potential lj
```

Two files and one flag. It works, and it is the shortest of all the entry points.

- `--potential` defaults to `lj`. A run with no flag silently uses the Lennard-Jones model, so a user who forgets the flag gets a valid-looking barrier for the wrong potential.
- `--converged-force` defaults to 0.05, not 0.0514221. The default `--gp-model-profile extended` took 37 oracle calls on the pentamer and ended `Certified: no`. With `gprd_zbl` and 0.0514221 it took 21 calls and certified. The paper profile is not the default.
- The default output path is HDF5 (`gpr_neb_out.h5`) and the observation archive needs a readcon-db build. A build without it exits with status 2 unless `--gp-observation-archive off` is given.

## Command line: `gprd`

```sh :eval no :why quotes the shortest command to show its friction; the one-call and CLI pages run the working commands
gprd --pos start.con --potential lj
```

- It needs a start near a saddle. From a minimum it prints `Error: dimer search did not converge` after 31 calls. The message does not say that the start was the problem.
- `--converged-force` defaults to 0.0, which means the dimer's own `T_dimer` tolerance decides. It is not the 0.05 of `gprn`.
- The default model profile is `extended`, as for `gprn`.
- `Converged: yes` prints twice.
- `--orient` takes a file. There is no flag for a direction towards a second structure.
- `--gp-seed-archive DIR` seeds the dimer from a `gprn` archive. Only the UMA dimer tutorial and the flag reference mention it.

## TOML

- `gprn` and `gprd` read TOML only in a build with `-Duse_capnp=true`, and the default of that option is false. In the common build `gprn --config` prints `--config requires a build with use_capnp=true`, and `gprd --config` reads the file as `key = value` lines: a TOML file passes without an error, its section headers are skipped, and only the keys that carry a name of the text format take effect.
- In a build with `use_capnp`, `gprd --config` reads a path that ends in `.toml` as TOML and any other path as a binary Cap'n Proto file.
- At the time of the audit no key set the model profile. `gp.model_profile` now sets it for `gprn` and `gprd`.
- `[band] converged_force` and `[run] converged_force` are two keys for one setting.
- At the time of the audit Python had no TOML reader, so one file could not drive both interfaces. The `config=` argument of the one-call functions now reads the `gprn` file format.

## C and C++

- The C API has every search: `gpr_neb_search_gp`, `gpr_ocineb_search`, `gpr_dimer_search_report`, `gpr_minimize`. A call needs an oracle callback with a `user_data` pointer, a `gpr_atoms_t` descriptor, a `gpr_model_config_t` and a `gpr_neb_config_t` or `gpr_dimer_config_t` (each with a `*_defaults()` function), flat coordinate arrays and the counts. That is about 30 lines with error handling, which is normal for C.
- The reports are versioned by size, so the caller sets `struct_size`. The C reference documents this.
- The C++ `gpr::neb::gpNEB` and `runOCINEB` take config structs with C++ initialisers that differ from the CLI defaults.
- This branch adds `gpr::neb::applyPreset`, which sets the named preset `paper` on a `GPNEBConfig`, and `gpr_neb_request_model_profile` (ABI 1.18), which sets the profile of the next GP band of a C or Fortran caller and leaves `gpr_neb_config_t` as it was. It changes nothing else here. The C and C++ interfaces are for programs that embed the library, and the gain here is in the Python layer and the documents.

## Documentation

- The quickstart ran `gprn` from a clone. No page took a user from `pip install` to a converged search in Python.
- The Python tutorial builds its own two-atom potential and uses the class API with `gp`, `oracle`, `interpolate` and attributes.
- The README's first example was the `gprn` command line with seven flags.
- Nothing said how to start from your own band, a file or a dimer direction, or how to continue a search.

## Cross-cutting names

| Idea | Class API | Functions | CLI |
| --- | --- | --- | --- |
| calculator | `oracle=` | callable | `--potential` |
| force tolerance | `run(fmax=)` | config field | `--converged-force` |
| images between endpoints | list length | `n_images` | `--nimages` |
| dimer direction | `orient=` | `orient_init` | `--orient` |
| climbing image | `climb=` | config field | `--climbing-image` |
| outer step budget | `run(steps=)` | config field | `--max-iterations` |

## What this branch changes

The new calls are thin wrappers over the classes above. They add no search code.

- `gpr_optim.neb(reactant, product, calculator)` and `gpr_optim.dimer(start, calculator)` run one search each and return a result object. `gpr_optim.minimize(start, calculator)` does the same for a minimisation.
- A result holds the geometry (or band), energies, forces, the oracle-call count, the stop reason, a `converged` flag and the trained `gp`. A band result marks which energies were measured.
- A starting point is an `Atoms`, a list of `Atoms`, a `.con`, `.xyz` or other file, or an array with `species`. A band result is a valid start for `dimer`, and a result is a valid start for a second call of the same function.
- `dimer` takes an optional initial `mode`, or `towards=` a second geometry. The default is documented: a random direction over the moving atoms, drawn from `seed`.
- A setting that no argument names keeps the library default. For `neb` that is a force tolerance of 0.05 eV/Angstrom, the extended profile, the TPE acquisition and a linear band with `n_images=8`, as in `gprn`; for `dimer` the `T_dimer` of 0.1 eV/Angstrom, as in `gprd`; for `minimize` 0.005 eV/Angstrom. `gprn` differs in one default: it fits the hyperparameters with rgmin L-BFGS, and the library with SCG. The paper values are the named preset `paper`: `neb(..., preset="paper")` sets the tolerance of 0.0514221 eV/Angstrom and the `gprd_zbl` profile, and `dimer(..., preset="paper")` the tolerance only. An argument that is passed replaces the value of the preset.
- `neb`, `dimer` and `minimize` take `config=`: a TOML file or a mapping with its tables, which the loader of `gprn` and `gprd` reads, a native configuration object, or the record of an earlier result. A setting takes the argument that is passed, else the value of the preset, else that of the configuration, else the library default, so `config={}` runs as a call without it. `dimer` applies the `gp` keys that `gprd` applies to a dimer and raises an error for any other key.
- The names match across the two calls (`calculator`, `fmax`, `steps`, `seed`, `gp`, `verbose`, `logfile`, `trajectory`). An old name from the class API (`oracle`, `climb`, `orient`, `use_idpp`) raises an error that names the new one.
- An error names the argument and what to pass. An unknown keyword gets a suggestion, drawn from the wrapper and from the class behind it.
- `GPDimer` gains `forces`, `curvature` and `energy_zero_level`. Without `fmax` and `steps`, `GPDimer.run` keeps the `T_dimer` and `num_bigiter` of the dimer parameters, 0.1 eV/Angstrom and 300 as in `gprd`, where it used 0.05 and 200.
- `gpr_optim.neb` and `gpr_optim.dimer` are still the subpackages `gpr_optim.neb` and `gpr_optim.dimer`. Both are callable modules, so `from gpr_optim.neb import GPNEB` works as before.

Three pages cover the new calls: a Python quickstart, a how-to for starting points and a how-to for restarts. A fourth how-to covers the command line and TOML. The README's first example is now the Python call.

## What is left

- The paper values are not a default anywhere. Making them the library default would change the numerics of every run and every test baseline, so the branch keeps the library defaults in every interface. A Python run asks for them with `preset="paper"`, a `gprn` run passes the two flags or sets `band.converged_force` and `gp.model_profile`, and a C or Fortran caller sets `conv_tol` and calls `gpr_neb_request_model_profile`.
- `config=` with a file or a mapping needs the loader of `gprn` and `gprd`, which a build has only with `-Duse_capnp=true`. That option is off by default, and the default build raises `UnsupportedError` for a file or a mapping.
- A continued `neb` rebuilds the surrogate. The band engine does not read observations from a Python `GaussianProcess`. The shared `gp` collects the observations, and `dimer` uses them. Seeding the band engine would be a change in C++.
- The NEB result carries surrogate energies for unmeasured images. A final pass that measures every image would make the band energies exact at a cost of `n_images` calls. `neb` does not do it, because the call count is the quantity the search minimises.
- `neb` accepts `FixAtoms` only if the fixed atoms are identical in every image. Other constraints are refused.
- The distribution name is `gpr_optim`, and the repository and the preprint say GPRidge. There is no `gpridge` import alias.
