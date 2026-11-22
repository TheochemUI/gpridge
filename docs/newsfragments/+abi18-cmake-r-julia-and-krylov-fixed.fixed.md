Updated the CMake package helper and language bindings to pin ABI minor 18 consistently, added the missing R documentation aliases/usage entries for `model_set_linear_solver` and `model_linear_solver`, and exported those Julia bindings from `GPRidge.jl`.

For HS-SVD + operator-solver objective paths, geometry caching is now skipped on Krylov runs to avoid building the O(n^2) fit geometry, and a non-finite implicit objective no longer marks the training covariance as evaluated.
