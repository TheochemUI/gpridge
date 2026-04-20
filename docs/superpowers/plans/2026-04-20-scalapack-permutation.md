# ScaLAPACK Permutation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a generic exact symmetric permutation path around ScaLAPACK training and prediction, then verify its numerical equivalence and MPI scaling on `rg.cosmolab`.

**Architecture:** Build a deterministic permutation from observation/derivative structure, apply it only at the dense GP matrix/vector boundary, keep the current ScaLAPACK algorithm unchanged after permutation, and unpermute outputs at the boundary. Validate first with symbolic and dense numerical tests, then with the existing pixi MPI benchmark harness.

**Tech Stack:** C++, Eigen, MPI, ScaLAPACK, GoogleTest, SymPy, pixi

---

### Task 1: Reset To The Kept Checkpoint

**Files:**
- Modify: `gpr/linalg/ScalapackBackend.h`
- Modify: `gpr/linalg/ScalapackState.h`
- Modify: `gpr/ml/GaussianProcessRegression.inl`
- Modify: `python/tests/test_sympy_scalapack_gradient_blocks.py`

- [ ] **Step 1: Restore the last known-good tracked files**

Run: `git checkout -- gpr/linalg/ScalapackBackend.h gpr/linalg/ScalapackState.h gpr/ml/GaussianProcessRegression.inl python/tests/test_sympy_scalapack_gradient_blocks.py`

Expected: the bad distributed-inverse experiment is removed from the working tree.

- [ ] **Step 2: Verify only intended files remain dirty**

Run: `git status --short`

Expected: only documentation files created for this plan plus any unrelated untracked artifacts remain.

- [ ] **Step 3: Commit the spec and plan**

```bash
git add docs/superpowers/specs/2026-04-20-scalapack-permutation-design.md docs/superpowers/plans/2026-04-20-scalapack-permutation.md
git commit -m "docs(scalapack): add permutation design and plan"
```

### Task 2: Add Permutation Primitives With Dense Tests

**Files:**
- Create: `gpr/ml/PermutationUtils.h`
- Create: `tests/gpr/PermutationUtilsTest.cpp`

- [ ] **Step 1: Write the failing permutation utility tests**

Add tests for:
- stable grouping by derivative class
- permutation/inverse-permutation round-trip
- symmetric matrix permutation round-trip
- vector permutation round-trip

- [ ] **Step 2: Run the focused test target and verify failure**

Run: `pixi run -e scalapack bash -lc "meson setup build-scalapack-plan -Dlinalg_backend=scalapack -Dwith_tests=true -Duse_hdf5=false -Duse_capnp=false -Duse_readcon=false -Dwith_python=false -Ddo_install=false >/tmp/gpr-plan.log && ninja -C build-scalapack-plan tests/test_permutation_utils >/tmp/gpr-plan-build.log && build-scalapack-plan/tests/test_permutation_utils"`

Expected: compile or test failure because the helper does not yet exist.

- [ ] **Step 3: Implement minimal permutation helpers**

Add a header with:
- a `StructuredPermutation` POD containing `perm` and `inv_perm`
- `buildStructuredPermutation(ind_Ddim, uDdim)`
- `permuteVector`
- `permuteSymmetricMatrix`
- `unpermuteVector`
- `unpermuteSymmetricMatrix`

- [ ] **Step 4: Re-run the focused test**

Run the same command as Step 2.

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add gpr/ml/PermutationUtils.h tests/gpr/PermutationUtilsTest.cpp
git commit -m "feat(scalapack): add structured permutation helpers"
```

### Task 3: Wire Permutation Into GP Dense Boundaries

**Files:**
- Modify: `gpr/ml/GaussianProcessRegression.h`
- Modify: `gpr/ml/GaussianProcessRegression.cpp`
- Modify: `gpr/ml/GaussianProcessRegression.inl`

- [ ] **Step 1: Add a failing regression test for dense equivalence**

Add a test that computes the same dense training/prediction result with and without the permutation path enabled and checks equality within floating-point tolerance.

- [ ] **Step 2: Run the focused regression and verify failure**

Run: `pixi run -e scalapack bash -lc "ninja -C build-scalapack-plan tests/test_scalapack_scaling >/tmp/gpr-plan-build2.log && build-scalapack-plan/tests/test_scalapack_scaling --gtest_filter=ScalapackScalingTest.PermutedDenseEquivalence"`

Expected: FAIL because no permutation path exists yet.

- [ ] **Step 3: Apply permutation at the covariance/vector boundary**

Implement the smallest change that:
- builds one permutation per dense training/prediction call
- permutes the dense matrix/vector before ScaLAPACK entry
- unpermutes only outputs observed by callers

- [ ] **Step 4: Re-run the focused regression**

Run the same command as Step 2.

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add gpr/ml/GaussianProcessRegression.h gpr/ml/GaussianProcessRegression.cpp gpr/ml/GaussianProcessRegression.inl
git commit -m "feat(scalapack): permute gp dense boundaries"
```

### Task 4: Extend Symbolic And Numeric Exactness Coverage

**Files:**
- Modify: `python/tests/test_sympy_scalapack_gradient_blocks.py`

- [ ] **Step 1: Add failing symbolic/numeric permutation invariance tests**

Add cases covering:
- `tr(C^-1 dK)` invariance under symmetric permutation
- `b^T dK b` invariance under the same permutation

- [ ] **Step 2: Run the focused symbolic suite and verify failure**

Run: `pixi run -e symbolic derive-scalapack-gradient`

Expected: FAIL before implementation.

- [ ] **Step 3: Implement the test support with exact identities**

Keep the assertions self-contained inside the SymPy/numeric test file.

- [ ] **Step 4: Re-run the symbolic suite**

Run: `pixi run -e symbolic derive-scalapack-gradient`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/tests/test_sympy_scalapack_gradient_blocks.py
git commit -m "test(scalapack): verify permutation invariants"
```

### Task 5: Remote MPI Verification On `rg.cosmolab`

**Files:**
- Modify: none unless the run exposes a bug

- [ ] **Step 1: Push the branch tip**

Run: `git push origin HEAD`

Expected: remote branch updated.

- [ ] **Step 2: Update the remote checkout on `rg.cosmolab`**

Run: `ssh rg.cosmolab 'cd /tmp/gpr_optim-profile && git fetch origin && git checkout feat/scalapack-backend && git reset --hard origin/feat/scalapack-backend'`

Expected: remote checkout matches the pushed branch tip.

- [ ] **Step 3: Run symbolic verification remotely**

Run: `ssh rg.cosmolab 'cd /tmp/gpr_optim-profile && ~/.pixi/bin/pixi run -e symbolic derive-scalapack-gradient'`

Expected: PASS.

- [ ] **Step 4: Run the reproducible MPI scaling benchmark remotely**

Run: `ssh rg.cosmolab 'cd /tmp/gpr_optim-profile && ~/.pixi/bin/pixi run -e scalapack bench-mpi-scaling-self'`

Expected: report `np=1,2,4` training and prediction timings for the current branch.

- [ ] **Step 5: If scaling improves, extend to more ranks**

Run: the same task with the existing rank sweep controls if needed.

- [ ] **Step 6: Commit only if the remote numbers justify it**

```bash
git commit -m "perf(scalapack): improve scaling with symmetric permutation"
```
