BFGS now calls `rgmin_bfgs_hessian_update`. A pair that does not clear the
absolute 1e-12 floor on `y·s` or `|sᵀ B s|` returns
`RGMIN_HESSIAN_UPDATE_SKIPPED` and does not move the reference. Callers
compare that name. The rgmin minor floor stays 43 until Saddle tags the
minor that adds the export, and the pin check must require that minor
once the tag exists. `has_header_symbol` is the gate until then.
