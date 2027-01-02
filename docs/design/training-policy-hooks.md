# Training policy hooks

A search that owns a Gaussian process decides, on its own, when to call the
true potential, which of those calls become training rows, when to optimise
the hyperparameters, and when to rebuild the factor. This note maps those
decisions and the hook that lets a caller replace them without a second copy
of the driver.

The hook is a C++ virtual interface, `gpr::policy::TrainingPolicy`, and the
same methods on a Python object. A null pointer is the default. The search
does not call the interface, does not probe the posterior, and does not
allocate. `DefaultTrainingPolicy` answers with the flags the engine already
computed, so a search that is handed one matches a search that is handed
nothing.

The current C ABI is 2.1 (`GPR_C_ABI_MINOR` is 1). The 1.28 addition is the
C form of the row selection for the dimer: `gpr_training_config_t` carries a
`gpr_retain_rows_fn` callback, its user data and the FPS-EMD training-set
bound `max_observations`, and `gpr_dimer_search_training` installs the callback
as the dimer's `retain_training_rows`. The 1.29 addition,
`gpr_model_set_fit_rows` and `gpr_model_get_fit_rows`, bounds the rows of a
hyperparameter fit and leaves the training set alone. The 1.30 addition,
the surrogate trained on Hessians (`gpr_hgp_*`), is a model of its own. The C ABI 2.1 functions
`gpr_set_prior_mean_potential` and `gpr_model_set_prior_mean_potential`
select an rgpot potential for the residual mean. None of the additions
from 1.18 through 1.27 touches this interface: the 1.18
`gpr_minimize_request_max_inner_steps`, the 1.19 posterior solver selector,
`gpr_model_set_hssvd_backend`, `gpr_model_get_hssvd_backend` and
`gpr_model_config_t::use_hssvd_backend`, the 1.20 posterior-derivative and
rate-prefactor functions, the 1.21 vibrational-stencil request, the 1.22
rigid-null deflation getter and setter, the 1.23 free-energy surrogate
(`gpr_fes_*`), the 1.24 extent-checked
`gpr_model_predict_hessian_checked`, the 1.25 `prior_observations` field on
`gpr_neb_report_t`, the 1.26 scalar surrogate and parameter search
(`gpr_sgp_*`, `gpr_psearch_*`), and the 1.27 joint posterior covariance
(`gpr_model_posterior_covariance_batch`). The four-argument
`gpr::optim::gp_minimize` symbol is unchanged. The policy is a separate
overload.

## Where the engine decides

| Decision | Minimiser | GP-NEB and OCI-NEB | Dimer |
| --- | --- | --- | --- |
| Oracle, endpoints, certificates, stencils | The initial point is consulted. Its variance is not finite, so a variance policy defers. | Not consulted. Endpoints, current-chain certificates and force stencils are measured. | Curvature probes and the final certificate are not vetoed. |
| Oracle, initial perturbations | Consulted. The variance is not finite yet. | The initial design is not consulted. | |
| Oracle, trust exit | Consulted when the inner step reaches `trust_radius` (within `1e-9 * max(1, trust_radius)`) or leaves the union of the training rows' trust balls anywhere along the step, including intermediate points as well as the end point. The step is truncated to the first point it leaves the union. Consulted when that point is not already measured and the budget allows. A measured point that `retain_training_rows` or `max_training_points` removed is admitted again from its record without an oracle call, and that outer step retains once; the search stops if the point is still not held. | Folded into the acquisition batch. | The engine's EMD and IMSPE skips stay. A policy can suppress a call the variance check would still make. |
| Oracle, convergence check | Consulted when the surrogate gradient norm is below `conv_tol` and the point is not already stored. | Handled inline rather than through a separate hook. | The final certificate is not vetoed. |
| Oracle, variance | No built-in variance threshold. A threshold applies where a posterior exists. | The acquisition batch, after the planner has chosen targets. Energy variance is filled only when a policy is set. | `maybeSkipAccurateViaVariance`. When the built-in threshold is off, variance is computed only for a non-null policy. |
| Training admission | The initial point, every finite perturbation, every finite convergence row, and every finite trust-exit row. All finite measurements stay in exact raw-observation tracking; `select_training_points` filters admission into `ActiveLearningSession`. | Every measured acquisition row, after the session's exact-position merge. The policy is an extra filter. | `appendObservationIfInformative`, after the policy selects. The engine's EMD rule still runs on the rows that remain. |
| Prune | `max_training_points` capping after each admission (anchoring the best-observed and newest rows), then `retain_training_rows` once after the initial design and once per outer step, after that step's admission. Any non-identity removal marks the session un-fitted for the next `refitGP` pass. | The same, on the global training set. A cold session retains its endpoint rows once, before the first fit. Each outer step then retains once, after the acquisition batch. An accepted recovery-growth step records its measured row as a current-chain observation. The acquisition batch has already admitted that row, archived it and counted the draw, so a row the training set still holds is only certified: it is not appended again, whether or not a policy is set, and its multiplicity, the training revision and the archive do not change. A row the outer step's retention dropped is admitted again for its certificate. It is a new training row referencing an existing oracle result, so it is not archived a second time, the policy is not asked again and the refit that closes the step does not ask either. A row the batch never admitted is a new result: it is archived and retained once. Image indices, local observations, multiplicity and the factor are rebuilt at the current hyperparameters. The fitted revision does not advance. | At the start of `refitGPRModel`. `N_obs_init` becomes the kept initial prefix, or zero when that prefix is broken. The factor is rebuilt at the current hyperparameters before the fitted-kernel early return. |
| Hyperparameter refit | Via `ActiveLearningSession::refitGP` when observed rows changed (`hyperparametersNeedRefit()`), warm-started once initial geometries seed the kernel with objective-stationarity posterior refresh enabled. A refusal conditions at the frozen hyperparameters and advances the fitted revision without advancing initial-seed tracking. | The cold start, a frozen-environment update, and the post-acquisition refit. A refusal conditions at the current hyperparameters and sets the fitted revision, so the cadence does not undo it. | `optimizeGPRModel` when the existing condition says to optimise. A policy consults `should_retrain_hyperparameters` before reseeding so a freeze keeps the current hyperparameters and output transform intact even when stationarity skip is enabled. |
| Factor rebuild or append | `ActiveLearningSession` appends a suffix when the training set grows monotonically; a prune or a non-appendable update rebuilds the factor inside `refitGP`. When hyperparameters are frozen, `should_rebuild_factor` forces a full refactorisation (`true`) or appends to the stored factor when the new rows extend the cached prefix (`false`). | On both session and session-less NEB, when hyperparameters are frozen, `should_rebuild_factor` forces a full refactorisation (`true`) or appends to the stored factor when the new rows extend the cached prefix (`false`, rebuilding after a prune). | When hyperparameters are frozen, `should_rebuild_factor` forces a full refactorisation (`true`) or appends to the stored factor when the new rows extend the cached prefix (`false`, rebuilding after a prune). |
| Candidates | Inner surrogate L-BFGS convergence checks, trust-boundary exits, and initial perturbations. | The acquisition batch. One GP-OIE outer is about one image, plus stencil and rejected-proposal targets the planner added. | The midpoint, and a structural image-1 probe. |

A policy can suppress a call or a refit the engine was about to make. It
cannot force one the engine declined. `engine_would_call_oracle` is true at
every site that consults the policy.

Withholding an acquisition row can make the planner ask for the same
geometry again. That is the caller's choice. The local-tier Cartesian model
keeps its own window and refit schedule. Standard and true-potential AIE
have no surrogate decision to consult.

## Interface

```
should_call_oracle(state) -> bool
select_training_points(candidates, current_set) -> indices
should_retrain_hyperparameters(state) -> bool
should_rebuild_factor(state) -> bool
retain_training_rows(rows) -> indices
```

`should_rebuild_factor` is read only when the hyperparameters are not
refit. A refit rebuilds the factor because the hyperparameters changed.
`retain_training_rows` is read after admission. An identity index list does
not rewrite the training set and does not advance the training revision.
Any other list leaves the training set, the factor, the hyperparameter
vector, the counters and the index maps describing the same rows. A freeze
does not leave a factor that was built at a reseeded theta.

`SearchState` carries the search kind, the oracle role, the iteration, the
oracle count, the training size, the refit count, the image index, the
energy and force variances, the trust radius, the distance to the training
set, and the three engine flags. `positions` and `gp` are valid only for
the call. Python receives copies: a position vector and the packed
hyperparameters. It does not receive the live model.

Python callbacks run with the GIL acquired for the call and released again
before the search continues. The binding holds the policy and the oracle
callable by reference. The dimer's Python policy owner is a shared pointer
whose deleter acquires the GIL before destroying the policy. It does not
copy either object into a raw pointer that is released while the GIL is
released. A callback that raises, or that
returns a value of the wrong type, becomes `InvalidArgumentError`. An
object with none of the five methods is rejected before the search starts.
A missing method uses the C++ default for that decision.

The searches that take the policy are `gp_minimize`, `gpNEB` (the pointer
lives on `GPNEBConfig`), `runOCINEB`, and `AtomicDimer::setTrainingPolicy`.
`runOCINEB` labels the state `oci_neb` and installs the same pointer on the
dimer bursts. Other entry points can forward the same object later.

## Recipes

`SizeCapPolicy(max_size)` admits rows and then keeps `max_size` of them by
farthest-point selection. Row 0 stays. Each later row maximises the
Euclidean distance to the nearest kept row. Ties take the lowest index.
The returned indices are sorted. `max_size` is an integer of at least 1.

`DistanceDedupPolicy(min_distance)` drops a candidate whose Euclidean
distance to a kept row is strictly below `min_distance`. The distance is
the norm of the flat coordinate difference, in the same unit as the
coordinates. Equality is kept. The comparison includes the current training
set and candidates accepted earlier in the same call. `min_distance` is
finite and positive.

`VarianceThresholdPolicy(variance_threshold)` allows a call the engine
wants only when the posterior energy variance is strictly greater than
`variance_threshold`, in eV^2. A variance that is not finite defers to the
engine. `variance_threshold` is finite and non-negative.

`FreezeHyperparametersPolicy(freeze_after_oracle_calls)` allows a refit the
engine wants while `oracle_calls` is strictly below that count. Zero
freezes before the first fit: the seeded hyperparameters are kept and the
optimiser does not run. The count is an integer of at least 0.

The same four classes are in `gpr/policy/TrainingPolicy.h` and
`python/gpridge/policy.py`.
