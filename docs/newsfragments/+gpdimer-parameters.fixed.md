`GPDimer.run` now runs with the dimer settings `gprd` uses
(`canonical_dimer_parameters()`: separation, rotation and translation methods,
tolerances, phase limits), takes `fmax` as the force criterion and `steps` as
the outer-iteration limit, and accepts `max_oracle_calls`. It built its
parameters from `default_parameters()` alone, which leaves the dimer separation
and every tolerance at zero, so the images coincided, the curvature was NaN and
the outer loop never ended. `termination_reason` names why a run stopped, and
`AtomicDimer.execute` raises `ValueError` for a non-positive `dimer_sep`.
