# Sparse precision for the GP

Measured on develop `20571f3de`. The search is unchanged. No option was
added, so there is no second campaign.

The numbers below are from `tests/gpr/ml/SparsePrecisionTest.cpp`,
compiled with `g++ -O3 -ffp-contract=off` and linked to linkcell 0.3.11
and minimage 0.2.0. OpenBLAS is the Eigen BLAS. Each line is one run of
that test.

## What was not changed

gpridge's surrogate is the derivative-enhanced Sexpat GP: one energy
and the Cartesian forces at each geometry, factored by a dense
Cholesky. Neighbour lists of atoms stay on the existing path
(`cutoffNeighbors`: linkcell when every axis is periodic, Vesin
otherwise). Replacing that path is `improve/use-lode-crates`.

Vecchia conditioning sets are a distance matrix on the geometries.
`lc_knearest` is a 3D periodic search and does not take a 3N metric.
That gap is in `docs/dev/upstream-requests.md`.

## Linkcell and minimage

Same orthorhombic box, points inside it. linkcell's k nearest indices
sit inside the k nearest minimum-image neighbours from `mi_dist2_many`,
and each stored squared distance matches `mi_dist2`.

```
n=48  k=5  link_s=0.000376538  minimage_brute_s=9.9629e-05  max_abs_d2=1.42109e-14
n=2048 k=5 link_s=0.0021194    minimage_brute_s=0.00551886
```

At 48 points the direct minimage scan is faster. At 2048 points the
cell walk is faster. A molecule in these searches has tens of atoms, so
a cell walk does not make the GP cheaper. The pair list at cutoff 3.5 Å
on 24 points in a 10×8×11 Å box has 130 rows; every shift's squared
distance matches `mi_dist2_shifted_many` to `5.32907e-15`.

## Vecchia

Block Vecchia (Katzfuss and Guinness 2021): max-min order, each
geometry's energy and `d` derivatives conditioned on the k nearest
previous geometries. `k = n-1` is the exact inverse Cholesky.

Squared exponential, length = twice the median nearest-neighbour
distance, jitter `1e-8`. The force tolerance used as a scale is
`0.0514221` eV/Å. `m` is the observation count, `n (1+d)`.

Exact recovery, a 12×3 design, `k = 11`, `m = 48`:

```
dense_s=2.505e-05  vecchia_s=0.000118874
dmean=3.28981e-12  dgrad=4.31293e-11  dhess=4.16334e-08
```

The sin design `sin(i (a+1) 0.17) * 0.35` is a curve in R^21. A Gaussian
cloud (`std::mt19937` seed 20571, scale 0.35) is not.

| design | n | d | k | m | dense s | Vecchia s | max \|Δ mean\| | max \|Δ grad\| | max \|Δ Hess\| | \|Hess\| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| curve | 24 | 21 | 4 | 528 | 0.004209 | 0.002055 | 0.000972 | 0.01664 | 0.1233 | 0.2571 |
| curve | 24 | 21 | 16 | 528 | 0.003269 | 0.02491 | 0.000259 | 0.003545 | 0.04405 | 0.2571 |
| curve | 48 | 21 | 8 | 1056 | 0.02686 | 0.01615 | 6.63e-5 | 0.01376 | 0.5275 | 0.3224 |
| curve | 64 | 21 | 8 | 1408 | 0.05555 | 0.02270 | 8.48e-10 | 5.17e-8 | 8.43e-7 | 2.828 |
| cloud | 24 | 21 | 8 | 528 | 0.003119 | 0.006467 | 0.004063 | 0.05544 | 0.2187 | 0.3086 |

On the cloud, `k = 8` is already slower than the dense factor and the
gradient error `0.05544` is above `0.0514221`. The Hessian error is
the same size as the Hessian whenever the geometries still inform each
other (`0.123`, `0.527`, `0.219`). The one row that matches the dense
posterior to `1e-7` (`n = 64` on the curve) does not make the factor
the thing to ship: a dense factor of a 1408×1408 matrix took `0.056` s,
and a wrong Hessian changes the saddle step. The factor is not turned on.

## SPDE / GMRF

Lindgren, Rue and Lindström (2011): a Matérn field on a domain of
dimension `d` is a solution of `(κ² - Δ)^{α/2} u = W` with
`α = ν + d/2`. A finite-element discretisation of that operator is a
sparse precision on the mesh.

Matérn 1/2 on 40 evenly spaced points of a line, length 0.25. The
precision is tridiagonal. Fraction of Frobenius mass outside bandwidth
1: `7.69335e-24`.

That is a 1D Markov process. It is not the training matrix of the
search. The search GP is Sexpat on inverse-distance features of a 3N
geometry, with force observations. There is no mesh of that space.

Matérn 5/2 on the same 20-point curve in R^21, ordered max-min, length
twice the median nearest neighbour. Fraction of precision mass outside
bandwidth 7: `0.0571468`. A banded factor would drop that mass. In 3N
the SPDE order is `ν + 3N/2`, and there is nothing to hang a finite-element
stencil on. A GMRF on arc length or on the min-mode coordinate would be
a different model. It would not supply the Cartesian force and Hessian
the band and the dimer share. It is not a factorisation of the current GP.

## Wendland

`φ(r) = (1-r)_+^4 (4r+1)` is zero at `r ≥ 1`. On the 20-point curve in
R^3 with radius equal to the length scale above, 80 of 400 Gram entries
are nonzero and the smallest eigenvalue is `0.440804`. A dense Cholesky
of a 20×20 matrix is not a cost. In the derivative GP the matrix is
`n(1+3N)`, and a cutoff that leaves it correlated in 21 dimensions does
not stay as sparse as a 3D pair list: distance concentration fills the
ball. The kernel is not substituted for Sexpat.

## Campaign

The published argv files are
`results/gpridge-0.5.0-baker-r1/baker/<cell>/band/gprn.argv.json` (24
cells) and
`results/gpridge-0.5.0-birkholz-r1/birkholz/<cell>/saddle/gprd.argv.json`
(20 cells; the certificate is the saddle stage). Each command is
`srun --ntasks=4 --cpus-per-task=2` plus the driver. Baker HCN is
`--nimages 18 --seed-full-chain true --seed 42 --converged-force
0.0514221 --max-wall-seconds 14400 --linalg-mode library
--linalg-threads 2 --potential uma --task-name omol --device cpu`, and
it does not pass `--oracle-path`, so the driver default applies.
Birkholz saddles read `--gp-seed-archive` from that cell's band archive.

No flag was added. `gprn` and `gprd` did not finish building in this
environment: `gpr/linalg/TwoStageEigen.cpp` does not see `dgeqrf_`,
`dlarft_`, `dlarfb_`, or `dsbevd_`. No cell was run, so there is no
measured call count, wall time, or certificate index to put in a table.
The counts named in the task brief are not repeated here as measurements.
