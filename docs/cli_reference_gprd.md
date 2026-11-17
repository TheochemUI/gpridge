# gprd CLI reference

`gprd` is the GP-accelerated atomic dimer driver, built from `main.cpp`.
It reads a CON geometry with `--pos` and, optionally, a parameter file with `--config`:

```
./builddir/gprd --pos reactant.con --potential lj
```

The table lists every option the executable accepts, in the order `--help` prints them.
The argument placeholder and the help text are the ones `main.cpp` registers, and the type is read from the placeholder.
An unrecognized option is an error that prints the usage line and exits non-zero.
Options written `[BOOL]` take an optional value: a bare option sets it true, and `false` or `0` sets it false.
Options written `BOOL` require a value; omitting it is an error.
The flags shared with `gprn` have the same meaning there; see `cli_reference.md`.

| Option | Argument | Type | Description |
| --- | --- | --- | --- |
| `--help` |  | flag | show this help message and exit |
| `--version` |  | flag | print version information |
| `--pos` | `FILE` | path | input positions file |
| `--config` | `FILE` | path | config/parameters file (.bin etc) |
| `--orient` | `FILE` | path | orientation file |
| `--predict-sum` | `compensated\|scheme1\|scheme2\|kernel_float` | string | Predict product. `compensated` sums each TwoProductFMA expansion and rounds once, and is the default. `scheme1` is Ozaki Scheme I, `scheme2` is Ozaki Scheme II, and `kernel_float` is the Scheme II product formed with kernel_float vectors. |
| `--mlflow-store` | `DIR` | path | MLflow file store directory (mlruns) written directly by this process |
| `--mlflow-tracking-uri` | `URI` | string | running MLflow tracking server (`http://host:port`) the run is streamed to |
| `--mlflow-experiment` | `NAME` | string | MLflow experiment name |
| `--mlflow-run-name` | `NAME` | string | MLflow run name |
| `--mlflow-tag` | `KEY=VALUE` | string | MLflow run tag (repeatable) |
| `--mlflow-timeout-seconds` | `SECONDS` | float | timeout per MLflow REST request |
| `--gp-environment-types` | `FILE` | path | fixed environment types: atom index, atomic number, and type per row |
| `--gp-nonperiodic` | `BOOL` | bool | use an isolated molecular GP and exclude rigid rotations independently of the CON vacuum box |
| `--gp-seed-con-forces` | `BOOL` | bool | seed training from a finite energy and a complete force section already stored in the input CON; default false, so the oracle evaluates that geometry |
| `--dimer-project-rotations` | `BOOL` | bool | exclude molecular rigid rotations from measured dimer orientation searches; default true |
| `--force-stop-certificate` | `BOOL` | bool | certify the midpoint whose true force is under tolerance: measure one Cartesian stencil, accept a first-order saddle and leave a higher-order point along its extra negative mode; false returns at the force stop and leaves the index to a separate validation; default false, implied by `--oracle-stencil` |
| `--dimer-index-recovery` | `BOOL` | bool | measure the Hessian index at a force-converged point inside the search and leave a higher-index point; false stops at force convergence; default true |
| `--dimer-energy-floor` | `EV` | float | absolute energy of the higher search endpoint; a measured partitioned-RFO refinement that steps below it is abandoned for the order-one restart |
| `--dimer-index-frequency-resolution` | `CM-1` | float | wavenumber below which the in-search index test treats a mode as flat; default 0, the stencil error alone |
| `--gp-active-posterior` | `BOOL` | bool | fit active corrections to a retained full GP when minimum-mode predictions remain trusted |
| `--gp-environment-residuals` | `BOOL` | bool | compare pair, SOAP and pair+SOAP active corrections using conditional NLML and whole-geometry LOO |
| `--gp-atomic-environments` | `BOOL` | bool | fit the variational atomic-environment model, retaining all energies and forces; default false; requires featomic |
| `--gp-additive-pair-residuals` | `BOOL` | bool | compare an additive two-body correction, one squared exponential per pair type on the inverse distance summed over pairs, alone and on top of the pair correction (default false) |
| `--gp-ls-seed-chemical-floor` | `BOOL` | bool | seed each pair-type length scale no shorter than the descriptor scale of its covalent radii; a supplied-seed cluster of rows spans far less than one length scale and its spread seeds a collapsed kernel (default true) |
| `--gp-prior-mean-statistic` | `mean\|max` | string | statistic of the residual training energies the GP reverts to away from its data (default mean) |
| `--gp-observation-archive` | `MODE` | string | off\|auto\|<dir>: readcon-db archive of every accurate observation (auto = <pos dir>/obs-archive) |
| `--gp-population-prior` | `FILE` | path | population prior table of log length scales per element pair (gpr/prior/PopulationPrior.h) |
| `--gp-seed-archive` | `DIR` | path | readcon-db archive whose rows (raw energies, as a band writes them) seed the dimer's training set |
| `--gp-seed-noise` | `POLICY` | string | destination\|archive: likelihood noise for the seeded GP |
| `--gp-fit-only` | `REPORT` | string | fit seeded observations without oracle calls and write a JSON report |
| `--gp-fit-warm-start` |  | flag | fit-only: start from the checked archived kernel |
| `--gp-fit-full-data` |  | flag | fit-only: optimize on every archived observation |
| `--gp-fit-check-gradient` |  | flag | fit-only: audit the fitted MAP gradient with bounded finite differences |
| `--gp-dimer-trace` | `MODE` | string | off\|auto\|<dir>: readcon-db dimer trajectory corpus (auto = <pos dir>/dimer-trace) |
| `--oracle-stencil` | `PATH` | path | measure an independent Cartesian saddle stencil across MPI ranks and write raw energies and gradients |
| `--oracle-stencil-step` | `ANGSTROM` | float | finite positive Cartesian validation displacement |
| `--weak-mode-continuations` | `COUNT` | int | continuations along the softest weak mode from a midpoint whose weak modes the complete stencil cannot certify positive; default 3; 0 returns it at once |
| `--model` | `PATH` | path | metatomic .pt or UMA/OMol AOTI .pt2 model path |
| `--potential` | `NAME` | string | Select an rgpot backend; `--list-potentials` lists the names, aliases and build requirements. |
| `--list-potentials` | none | flag | Print backend availability without loading a model or reading a geometry. |
| `--potential-config` | `FILE` | path | Unpacked Cap'n Proto `PotentialConfig` from the canonical rgpot schema; its arm must match the selected backend. See the shared configuration example in the gprn reference (section "Shared oracle configuration"). |
| `--oracle-path` | `engine\|direct` | choice | Select the rgpot engine plugin or the compiled-in backend. When omitted, the available route is selected; UMA and OMol use the engine plugin when it is available. |
| `--potential-library` | `VALUE` | path | engine library to load instead of the name's default (--oracle-path engine) |
| `--engine-dir` | `VALUE` | path | directory holding the engine libraries (--oracle-path engine; else $RGPOT_ENGINE_PATH) |
| `--device` | `VALUE` | string | metatomic/uma device: cpu\|cuda |
| `--task-name` | `VALUE` | string | UMA task head (default omol) |
| `--uma-charge` | `N` | int | UMA total charge (default 0) |
| `--uma-spin` | `N` | int | UMA spin multiplicity (default 1) |
| `--lammps-params` | `VALUE` | path | LAMMPS parameters file for --potential lammps: pair_style, pair_coeff, and type lines |
| `--cpmd-scf-max-iter` | `N` | int | SCF steps one CPMD force call may spend; a call that reaches it fails and the search rejects the geometry (default 400) |
| `--cpmd-scf-convergence` | `TOL` | double | CPMD CONVERGENCE ORBITALS criterion (default 1e-5) |
| `--cp2k-max-scf` | `N` | int | Inner SCF steps per OT cycle of one CP2K force call, inside 10 outer cycles; a call that ends unconverged fails and the search rejects the geometry (default 30) |
| `--cp2k-eps-scf` | `TOL` | double | CP2K EPS_SCF criterion of the default cp2k deck (default 1e-9) |
| `--mopac-charge` | `N` | int | OpenMOPAC net charge (default 0) |
| `--mopac-spin` | `N` | int | OpenMOPAC spin excitations, not multiplicity (default 0) |
| `--mopac-model` | `N` | int | OpenMOPAC model; 4 is AM1 (default 4) |
| `--gp-variance-convention` | `NAME` | string | reported posterior variance: latent (nugget-free, every backend agrees) or predictive (classic, nugget included); default latent |
| `--linalg-threads` | `N` | int | dense linear-algebra threads: Eigen, OpenBLAS, OpenMP (default 1) |
| `--linalg-mode` | `NAME` | string | distributed factorization: reproducible (tile-ordered kernels, same bits at every rank and thread count) or library (ScaLAPACK/SLATE routines, threaded BLAS); default reproducible |
| `--oracle-batch-chunk` | `K` | int | oracle points per batch chunk shared out over the MPI ranks: 0 evaluates every point a rank owns in one call, K cuts a step into contiguous chunks of K (default 0) |
| `--kernel-threads` | `N` | int | independent kernel-block threads per MPI rank (default 1) |
| `--environment-gpu-library` | `PATH` | path | stdpar GPU library for environment GP fitting and prediction |
| `--training-product-library` | `PATH\|scheme2:ENGINE` | string | Scheme II product for training matrices: a GPU library path or `scheme2:fp64` / `scheme2:int8` for the CPU engines, with optional `:moduli=`, `:bits=`, `:provider=`, and `:library=` settings. See {doc}`training products <training_products>`. |
| `--nwchem-basis` | `NAME` | string | NWChem Gaussian basis (default sto-3g) |
| `--nwchem-theory` | `NAME` | string | NWChem theory: scf\|dft\|b3lyp\|blyp\|... (default scf) |
| `--nwchem-scf-type` | `NAME` | string | HF: rhf\|uhf\|rohf; DFT: XC name e.g. b3lyp (not uhf). Default rhf |
| `--nwchem-dft-xc` | `NAME` | string | DFT XC (e.g. b3lyp); promoted into scf-type when scf-type is still rhf\|uhf\|rohf |
| `--nwchem-dft-energy-convergence` | `TOL` | float | optional DFT energy convergence in Hartree (0 = NWChem default) |
| `--nwchem-charge` | `N` | int | total charge (default 0) |
| `--nwchem-multiplicity` | `N` | int | spin multiplicity 2S+1 (default 1; use 2 for doublets). Open shell is mult, not scf-type uhf |
| `--curvature-mode` | `MODE` | string | curvature-mode exact\|finite_difference |
| `--actdist-fro` | `A` | float | frozen-atom activation radius |
| `--evict-frozen` |  | flag | evict-frozen |
| `--nn-frozen` | `N` | int | Frozen atoms nearest to any moving atom; at least three that do not lie on one line |
| `--radius-only` |  | flag | radius-only (disables nn_auto) |
| `--uncertainty-mode` | `MODE` | string | uncertainty-mode map\|bma\|laplace\|eb\|svgd |
| `--hyperparameter-mode` | `MODE` | string | hyperparameter-mode scg\|inla\|map_lbfgs\|rgmin_scg\|rgmin:<method> (rgmin needs a build that links it; methods: lbfgs bfgs sr1 sr2 steepest adam bb fire fire2 dogleg and the NLCG family) |
| `--hyperparameter-objective` | `OBJ` | string | hyperparameter-objective nlml\|loo |
| `--variance-accept-tau` | `TAU` | float | variance-accept-tau |
| `--variance-accept-tau-relative` | `TAU` | float | variance-accept-tau-relative |
| `--theta-shift-skip-tol` | `TOL` | float | theta-shift-skip-tol |
| `--theta-shift-skip-auto` | `[BOOL]` | bool | theta-shift-skip-auto [true\|false] (bare=true) |
| `--scalapack-block-size` | `N` | int | ScaLAPACK block size of the distributed kernel factorization; 0 uses the backend default |
| `--scalapack-nprow` | `N` | int | ScaLAPACK process-grid row count; 0 uses the backend default |
| `--gp-map-warm-start` | `[BOOL]` | bool | transplant the previous MAP fit's curvature record into the next fit (taken when it describes the new objective); false opens each fit afresh at the previous optimum [true\|false] (bare=true) |
| `--gp-anneal-stage` | `[BOOL]` | bool | anneal box-ensemble stage before the local hyperparameter fit [true\|false] (bare=true) |
| `--gp-anneal-budget` | `N` | int | work units of the anneal stage (0 = what the last local fit spent) |
| `--gp-anneal-replicas` | `N` | int | chains of the anneal stage (4) |
| `--gp-anneal-every` | `N` | int | run the stage on every N-th full fit (0 = on the first and on evidence against the surrogate) |
| `--gp-variance-subset` | `N\|auto` | string | posterior variances conditioned on the nearest N training configurations only, or on the search footprint (auto); 0 = the full solve |
| `--report-level` | `N` | int | report-level |
| `--dimer-imspe-soft-threshold` | `TH` | float | dimer-imspe-soft-threshold |
| `--dimer-imspe-history-size` | `SZ` | int | dimer-imspe-history-size |
| `--dimer-pre-oracle-emd-near-skip` | `[BOOL]` | bool | dimer-pre-oracle-emd-near-skip [true\|false] (bare=true) |
| `--dimer-rgmin-translation` | `BOOL` | bool | take the dimer translation step from a bounded rgmin session (default true when rgmin is linked) |
| `--dimer-hssvd-analytic-curvature` | `[BOOL]` | bool | dimer-hssvd-analytic-curvature [true\|false] (bare=1) |
| `--eval-image1-each-phase` | `BOOL` | bool | eval-image1-each-phase {true\|false} |
| `--convergence-force-norm` | `NORM` | string | `l2`, `linf`, or `max_force_on_atom` selects the force norm used for convergence checks. |
| `--converged-force` | `EV_PER_A` | float | true-PES force norm that ends the search, in eV/A; overrides `T_dimer` |
| `--gp-hssvd` | `[BOOL]` | bool | gp-hssvd (stable-basis GP solver); bare or [true\|false] |
| `--principled-nugget` | `[BOOL]` | bool | scale-aware kernel diagonal regularization; [true\|false] (default=true) |
| `--gp-subset-failure-escalation` | `[BOOL]` | bool | refit on every retained row after a hyperparameter fit on the farthest-point subset fails to converge; false keeps the subset estimator and escalates only when its objective is not evaluable [true\|false] (default=true) |
| `--gp-skip-unchanged-subset-fit` | `[BOOL]` | bool | skip the hyperparameter fit when an append leaves the fit subset and theta as the last converged fit left them [true\|false] (default=false) |
| `--gp-initial-log-move` | `DISTANCE` | float | largest distance, in log-hyperparameter units, the first step of a cold rgmin MAP fit may move the parameters; 0 leaves the first step to the solver (default=1) |
| `--gp-initial-log-move-scope` | `SCOPE` | string | how --gp-initial-log-move is applied: session lowers the opening step of each line search in a cold session so its first trial moves at most the distance; first-step caps the first step of a cold fit only (default=session) |
| `--kappa-max` | `K` | float | condition-number cap under --principled-nugget; <=1 selects the machine precision default |
| `--gp-hssvd-objective-contractions` | `[BOOL]` | bool | gp-hssvd-objective-contractions [true\|false] (bare=true) |
| `--gp-hssvd-dual-chop-tol` | `TOL` | float | gp-hssvd-dual-chop-tol |
| `--gp-hssvd-dual-randomized-sketch` | `N` | int | gp-hssvd-dual-randomized-sketch |
| `--gp-hssvd-dual-lapack-rrr` | `[BOOL]` | bool | gp-hssvd-dual-lapack-rrr [true\|false] (bare=true) |
| `--gp-hssvd-local-active-set-size` | `N` | int | gp-hssvd-local-active-set-size |
| `--gp-hssvd-local-posterior-active-set-size` | `N` | int | gp-hssvd-local-posterior-active-set-size |
| `--gp-no-output-norm` | `[BOOL]` | bool | gp-no-output-norm [true\|false] (bare=true) |
| `--gp-output-scale-floor` | `[BOOL]` | bool | floor the output standardization scale at the energy the gradient data imply [true\|false] (default=false) |
| `--gp-zbl-prior-mean` | `[BOOL]` | bool | gp-zbl-prior-mean [true\|false] (bare=true) |
| `--gp-ff-prior-mean` | `[BOOL]` | bool | gp-ff-prior-mean [true\|false] (bare=true); Teng Morse force-field prior, default off |
| `--gp-pair-cutoff` | `ANGSTROM` | float | Sexpat cutoff radius; zero keeps unbounded pairs |
| `--gp-pair-cutoff-width` | `ANGSTROM` | float | C2 shell width; zero selects min(1 A, cutoff / 5) |
| `--gp-learn-noise` | `[BOOL]` | bool | gp-learn-noise [true\|false] (bare=true); learn the likelihood noise under the NLML objective |
| `--gp-robust-nu` | `NU` | float | Student-t degrees of freedom of the robust row model (one EM sweep per full-data rebuild); 0 keeps the Gaussian likelihood |
| `--ls-prior` | `[BOOL]` | bool | ls-prior [true\|false] (bare=true, default true) |
| `--gp-lognormal-magn-prior` | `[BOOL]` | bool | gp-lognormal-magn-prior [true\|false] (bare=true, default false); log-normal prior on magnSigma2 |
| `--gp-model-profile` | `NAME` | string | gp-model-profile {chemgp\|gprd_zbl\|extended} |
| `--use-psis-laplace` | `BOOL` | bool | use-psis-laplace {true\|false} |
| `--use-psis-deterministic` | `BOOL` | bool | use-psis-deterministic {true\|false} |
| `--use-delta-method` | `BOOL` | bool | use-delta-method {true\|false} |
| `--rff-features` | `D` | int | rff-features <D\|auto> |
| `--rff-force-tol-fraction` | `FRACTION` | float | rff-force-tol-fraction <fraction in [0, 1)> |
| `--profile-dimer-times` | `[BOOL]` | bool | profile-dimer-times [true\|false] (bare=true) |
| `--dimer-kappa-beta` | `LENGTH` | float | Basin constrained kappa dimer switching length (0 disables; paper uses 5 A) |
| `--uncertainty-aware-rotation` | `[BOOL]` | bool | UA-Dimer: rotate against the surrogate's force variance metric [true\|false] (bare=true) |
| `--profile-energy-split` | `[BOOL]` | bool | profile-energy-split [true\|false] (bare=true) |
| `--profile-gradient-split` | `[BOOL]` | bool | profile-gradient-split [true\|false] (bare=true) |
