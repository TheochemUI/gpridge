# Merge resolution

`git merge --no-ff 1c83e9db` of develop `1c83e9db93b5ab6ebf45f32b847edb51477e6452` into `feat/grid-invariant-determinism` at `e02563117fec2cff6ed00099dfe61e9296a9ebb0`.

## `.github/workflows/correctness.yml`

HEAD kept the kernel-and-parser sanitizer job and added `gp-neb-simd-baseline`. That job builds one reference (`simd_baseline` empty, Highway disabled) and one candidate (`x86-64-v2`, `x86-64-v3`, `native`, and `x86-64-v3` with Highway) on the same runner, then compares the C and Fortran GP-NEB trajectories with `scripts/check_gp_neb_invariance.py`.

develop renamed that sanitizer job to "Sanitizers, C API checks and fuzzers", turned on ASAN stack traces, UBSan suppressions, and a 300-second fuzz budget, and added `sanitizer-matrix`, which runs `scripts/run_sanitizer_matrix.sh` under clang with `OPTIONAL_SANITIZERS=thread`.

Kept develop's `sanitizers-and-fuzzers` job, HEAD's `gp-neb-simd-baseline` job, and develop's `sanitizer-matrix` job.

## `gpr/ml/gp/StableBasis.h`

HEAD documented that an in-range query cancels to a diagonal a few ulps of the prior, the rounding of the basis column norms.

develop documented that a self-covariance (`&Kstar == &Kright` and not a contracted mean) bounds a negative diagonal residue by `2 * eps * local_scale`, and that cross-covariances and contracted means are left unclamped.

Kept both statements. The function declaration is the one both sides already shared.

## `gpr/ml/gp/Variance.cpp`

This file merged cleanly. The comment from HEAD remains: an in-range diagonal is the rounding of the basis column norms. The clamp from develop remains: when `&Kstar == &Kright` and the call is not a contracted mean, a negative diagonal no larger than three times the local roundoff is capped at `2 * eps * local_scale` without flipping the sign. A different right operand, and every contracted mean, skip that cap.

## `tests/gpr/ml/gp/StableBasisTest.cpp`

HEAD required the in-range diagonal to be negative, to lie within `n` ulps of the prior, and to match the unclamped legacy subtraction bit for bit.

develop required that same diagonal to lie within `2 * eps * local_scale`, then perturbed the prior by 1.5 times the nominal bound and required the capped result to stay negative and inside the biased bound. It also required a distinct right-hand matrix and a contracted mean to stay unclamped and below `-1.25` times the nominal bound.

Kept every one of those checks. No tolerance was widened and no case was removed.

## Second merge: develop `94a7624a`

`94a7624a60db8a51f1988c96a1afb0a4f93d7fde` is `1c83e9db` plus pull request #385 (`fix(tests): link fake_engine against libdl`). It was merged with a second `git merge --no-ff`. The first merge commit was left as it is.

## `tests/meson.build`

Both `e0256311` and `1c83e9db` passed two `dependencies` arguments to the `fake_engine` shared library: `cpp_compiler.find_library('dl')` once before `include_directories`, and again under the comment that `dlsym` lives in libdl before glibc 2.34. #385 replaced that with one `dependency('dl')` entry. The merge of `94a7624a` keeps a single `dependencies` list containing both `dependency('dl', required: false)` and `cpp_compiler.find_library('dl', required: false)`, plus the glibc comment and `include_directories: gpr_optim_incdirs`.

## `docs/newsfragments/+fake-engine-libdl.fixed.md`

Added by #385. Kept as added.

## Follow-up in `gpr/ml/gp/StableBasis.cpp`

The merged cancellation checks both passed only when the in-range diagonal stayed bit-identical to the unclamped subtraction and inside `2 * eps * local_scale`. Thin SVD left off-diagonal gram entries that the small retained singular values amplified just past that bound, so the develop cap changed bits and the bitwise check failed. `factorize` now replaces those columns with their nearest orthonormal factor and applies the same factor to `W`, so `A W` stays aligned with `Psi`. The cap still bounds a self-covariance that is driven past the local roundoff, and cross-covariances and contracted means stay unclamped. No test tolerance was changed.

## `LocalLooGradientMatchesRichardson`

The retired-step check compares the closed-form gradient with a central difference at `cbrt(eps) * max(|w(j)|, 1)`. Component 0 differs by `4.9143896940773146e-07`. Component 1 differs by `1.152158621620103e-06`, which is past `1e-6`. The Richardson combination of steps `1e-3` and `5e-4` still matches the closed form inside `1e-8`, so the gradient is the derivative of that energy. The retired probe is the one that sits `1.52e-7` over the bound.

The same two residuals, to every printed digit, were measured at `e0256311`, at the `1c83e9db` merge `53d45a96`, at the `94a7624a` merge `e0666f14`, and at the polar-factor commit `49ed1246`. The polar factor of `Psi` and `W` is not on this objective, and neither merge resolution moved the residual. The failure is the scalar summation already present at `e0256311`. develop's vectorized order keeps the retired difference inside `1e-6`. The `1e-6` bound was not changed, and this follow-up does not alter the summation.

## Third merge: develop `8399b3c1`

`git fetch origin develop` returned `8399b3c1da257746d269e70ae18eadf778bb3b8c` (merge of pull request #419), which contains `8fa0697bf0ff0530410f589100b0b8321bcc8b14`. `git merge-tree` against `8fa0697` was clean. `git merge-tree` against `8399b3c1` conflicted in `tests/meson.build`, so that commit was merged with one `git merge --no-ff`.

HEAD registered every C API test, including `test_capi_gp_neb`, and saved that executable for `test_gp_neb_invariance`. develop skips `test_capi_gp_neb` and `test_fortran_gp_neb` when `-DUSE_RGMIN` is absent, and does not edit the sources that pin the rgmin call counts. The merge keeps those skips, still saves `capi_gp_neb_exe`, and runs `test_gp_neb_invariance` only when `-DUSE_RGMIN` is set, which the default build sets. The pinned counts and the invariance check stay on that build.
