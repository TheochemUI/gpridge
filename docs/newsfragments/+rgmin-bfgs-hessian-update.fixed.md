BFGS calls `rgmin_bfgs_hessian_update`. The library returns
`RGMIN_HESSIAN_UPDATE_SKIPPED` when `y·s` or `|sᵀ B s|` does not clear the
absolute 1e-12 floor, and that skip does not move the reference. A repeated
relation can still be accepted when a pair is already stored, the residual
is inside the relative resolution, and `y·s` is positive, without calling
the library. Callers compare the status name. The rgmin minor floor stays
43 until Saddle tags the minor that adds the export, and the pin check must
require that minor once the tag exists. `has_header_symbol` is the gate
until then.
