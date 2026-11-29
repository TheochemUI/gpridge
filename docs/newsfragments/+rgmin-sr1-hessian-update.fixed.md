SR1 calls `rgmin_sr1_hessian_update`, which is `sr1_hessian_update` with
no second copy of its arithmetic. The library leaves the matrix untouched
when any step or gradient entry is non-finite, when `δ·s` is non-finite,
when `|δ·s|` is at most 1e-12, or when `|δ·s|` is below `1e-8 ‖δ‖ ‖s‖`.
`δ·s` is the ndarray dot. That skip does not move the reference. A
negative-mode seed at Hessian scale 1e-12 is one of those skips; scales
above the floor still resolve. The local Nocedal–Wright acceptance check
is gone. Upstream reserves 7 for
`RGMIN_NOT_CONVERGED`, so the carried name is 8. Callers compare
`RGMIN_HESSIAN_UPDATE_SKIPPED` by name.
