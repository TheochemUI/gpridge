# ScaLAPACK Symmetric Permutation Design

## Goal

Improve exact MPI scaling for ScaLAPACK training and prediction by reducing redistribution and communication overhead through a generic symmetric permutation and tile-aware ordering, without changing GP mathematics.

## Problem

The current ScaLAPACK backend still shows worse training wall time as ranks increase. Existing profiling points to communication and redistribution costs rather than local kernel evaluation as the dominant issue. Experiments that changed inverse handling or partial distributed assembly did not fix this. The remaining exact lever is to change data ordering so that naturally-coupled rows and columns are clustered into larger contiguous tiles before ScaLAPACK distribution.

## Requirements

- Preserve exact GP results up to floating-point reordering.
- Work generically from `ind_Ddim` and observation structure; no PET-MAD- or CuH2-specific rules.
- Apply the same symmetric permutation to covariance, cross-covariance, derivative blocks, vectors, and outputs.
- Keep the existing ScaLAPACK algorithm in place after permutation.
- Validate exactness with symbolic and numerical checks.
- Benchmark only through reproducible `pixi` tasks and run those benchmarks on `rg.cosmolab`.

## Approaches Considered

### 1. Morton or scalar-space space-filling curves

Rejected as the first implementation. Morton order can help sparse traversal, but this backend is dense block-cyclic ScaLAPACK. A scalar Morton remap would obscure ownership and descriptor logic without directly matching the repetitive block structure already present in the GP matrices.

### 2. Pure retile / block-size tuning

Already explored partially and not sufficient on its own. It can still be layered on later, but it does not address the fundamental row/column ordering that drives communication volume.

### 3. Generic symmetric block permutation

Selected. Build a permutation from repeated observation groups and derivative channels, permute once at the matrix boundary, run the existing algorithm unchanged, then unpermute outputs at the boundary. This is exact and attacks communication/layout directly.

## Design

### Permutation model

Introduce a reusable permutation object that contains:

- `perm`: original-to-permuted index map
- `inv_perm`: permuted-to-original index map
- group metadata derived from repeated observation structure

The permutation will be constructed generically from `ind_Ddim` by grouping rows/columns into contiguous blocks that share the same logical observation family. The default policy is stable and deterministic:

1. group by derivative class (`0`, then unique derivative channels in encounter order)
2. within each class, preserve original relative order
3. emit one contiguous permutation over the full matrix

This keeps the design generic while still concentrating dense derivative subblocks.

### Application points

Apply permutation at the GP matrix boundary:

- training covariance `C`
- cross-covariance matrices
- RHS vectors such as `b`
- inverse-backed or solve-backed intermediate contractions when they are exposed as dense matrices

Unpermute only when returning data to code that still expects original ordering.

### Exactness argument

For any permutation matrix `P`, replacing `C` by `P C P^T`, `dK` by `P dK P^T`, and `b` by `P b` preserves:

- SPD property
- Cholesky factorization up to permutation
- `log det(C)`
- `b^T dK b`
- `tr(C^-1 dK)`

Therefore the GP objective and gradient are unchanged apart from floating-point reduction order.

### ScaLAPACK interaction

The existing ScaLAPACK backend remains unchanged initially. The first implementation changes the ordering of the dense matrices before they are scattered into block-cyclic layout. If the reordered matrices reduce pack/redistribution overhead and improve locality, training and prediction should scale better without backend surgery.

### Verification

- Extend symbolic/numeric permutation tests to prove invariance of the dense identities used in training.
- Add C++ regression coverage for permutation round-trips and exact equality of dense results.
- Use existing `pixi`-managed MPI scaling tasks on `rg.cosmolab` for `np=1,2,4`, then extend if the trend improves.

## Risks

- The simple grouping heuristic may be exact but insufficient for strong scaling improvement.
- Prediction may improve while training still remains dominated by another backend cost.
- Applying permutation too deep in the stack would create churn; the first cut must keep the boundary clean.

## Success Criteria

- Numerical equivalence to the unpermuted path on existing tests.
- Reproducible `pixi` MPI runs on `rg.cosmolab`.
- Better monotone scaling trend for training and prediction at least through `np=4`.
