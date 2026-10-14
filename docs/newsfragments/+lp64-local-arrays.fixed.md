`--linalg-mode library` no longer faults when a rank's share of the covariance
exceeds 2^31 - 1 entries, as at n = 100000 on four ranks. LP64 ScaLAPACK forms
local offsets in 32-bit integers; the factorization, substitutions and inverses
of such an order run on the tile kernels, which index in 64 bits, and the root
rank prints one line naming the routine, order and grid. Eigensolvers and SVDs
of such an order stop with an error before any work. Redistribution between
the root and the grid packs panels by hand, and the transposed factor moves
with 64-bit counts.
