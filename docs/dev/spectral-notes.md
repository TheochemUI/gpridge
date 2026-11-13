# Spectral, FFT and multipole approximations

No approximation was adopted. At the training sizes this code actually
factors, a dense Cholesky is already cheaper than a random-feature or
quadrature model that is still too inaccurate to stand in for it, and a
certified degree-10 minimax for `exp` is slower than libm on the kernel
assembly loop. The search path is unchanged, so no flag was added to a
published argv.

The measurements below were taken on one Intel Xeon, one OpenBLAS thread
(`openblas_set_num_threads(1)`), conda-forge g++ 15.3.0, OpenBLAS 0.3.34,
`-O3 -march=native`. The raw record is `bench/spectral/crossover.json`.
Fields printed with `std::to_string` are fixed-point with six digits after
the decimal, so a recorded `0` on a residual is only known to be below
`5e-7`. The exponential relative error was printed with `%.3e`.

## How a cell is run

The argument vector is the published file

```
results/gpridge-0.5.0-baker-r1/baker/<cell>/band/gprn.argv.json
results/gpridge-0.5.0-birkholz-r1/birkholz/<cell>/band/gprn.argv.json
results/gpridge-0.5.0-birkholz-r1/birkholz/<cell>/saddle/gprd.argv.json
```

from the Zenodo archive `gpridge-jcim-repro-2026.10.29.tar.gz` (record
23776354). Every gpridge flag in that file is kept. Nothing from an
external brief is substituted: there is no `--oracle-path` override (the
binary's default for UMA is the engine path; the Grignard band log of the
0.5.0 run records `oracle path=engine`), `--seed-full-chain` stays `true`,
`--nimages` stays 18, and `--max-wall-seconds` stays the value in the file
(about 899 s on the Grignard band, 14400 s on the Baker bands, force
tolerance 0.1 eV/Å on Birkholz and 0.0514221 eV/Å on Baker).

Birkholz certificate indices are read from the saddle stage (`gprd`), not
from the band. Baker cells in this archive have a band argv and a saddle
validation stencil, and no `gprd.argv.json`.

The files begin with `srun --ntasks=4 --cpus-per-task=2`. This host has no
SLURM, and the build used here is `-Dlinalg_backend=eigen` with
`use_mpi=false`, so the gpridge vector is executed as one process. That is
a deviation from the recorded launcher. The gpridge flags, including
`--linalg-threads 2` and `--linalg-mode library`, are not rewritten.
`--linalg-threads` still leaves Eigen and OpenBLAS at one thread
(`configureLinalgThreads`). No spectral option is appended, because none
was adopted.

Data paths in the argv point at
`.../publication-0.5.0-cb4dcae/data/` and at `/scratch/users/rog32/<job>/`.
Those prefixes are created on this host and filled from the same archive so
the argument strings themselves stay the strings in the file. The only
substituted token is the executable path, which names the 0.5.0 runtime in
the file and must name the binary built from this tree.

Two Birkholz bands were run this way with the `gprn` built from this
tree (`-Dlinalg_backend=eigen`, one process, compiler paused). No flag
was added.

| cell | argv | oracle calls to convergence | wall s | converged |
| --- | --- | ---: | ---: | --- |
| 11_grignard | `results/gpridge-0.5.0-birkholz-r1/birkholz/11_grignard/band/gprn.argv.json` | 39 | 94.3371 | yes |
| 16_oxirane | `results/gpridge-0.5.0-birkholz-r1/birkholz/16_oxirane/band/gprn.argv.json` | 47 | 62.3615 | yes |

Both logs record `oracle path=engine`. The breakdown for Grignard is
endpoints 2, initial 18, outer 19. Oxirane is endpoints 2, initial 18,
outer 27. Certificate counts in both lines are 0 because
`--ci-index-certificate` is `false` in the band argv.

The saddle stage is the Birkholz certificate. `gprd` was started from
`11_grignard/saddle/gprd.argv.json` with that file's flags. It loaded the
band archive this `gprn` had just written (39 observations) and then
exited with `kappa dimer requires RGSADDLE_LIBRARY with the kappa force
ABI: no library path`. This build links the rgsaddle headers only
(`meson.build` documents that `RGSADDLE_LIBRARY` selects the runtime) and
does not produce `librgsaddle.so`. No vibrational index was measured.
The 0.5.0 validation files in the archive are not this run.

Baker bands were not run. Each published `--max-wall-seconds` is 14400.
The approximation decision does not depend on them: nothing was added to
the argv, so a Baker run would be the same code path as these two bands.

## What was compared

The production kernel on the publication argv is the squared exponential
with `--gp-hssvd false`. Random Fourier features already exist
(`gpr/ml/RFFModel.h`) and are not requested. The Hilbert-space basis of
Solin and Särkkä is the HS-SVD path, also off in these argv files. Both
stay off.

Sexpat's stationary factor is `k = exp(-||r||^2 / l^2)`, whose spectral
measure is `N(0, 2/l^2)` (the comment in `RFFModel.h`). Matérn 5/2 is
`gpr/covariance_functions/Matern52.cpp`. Matérn 3/2 is the radial factor
`(1 + sqrt(3) r/l) exp(-sqrt(3) r/l)` used by the periodic Hessian kernel;
it is not the production band kernel.

Joint rows are `n (1+d)` for `n` geometries and `d` force components.
`docs/orgmode/development/developer/performance.org` quotes 40 observations
and `d = 6` (280 rows). Oxirane is 7 atoms (`d = 21`). `d = 69` is the
upper end named for these searches.

## Dense factor

One OpenBLAS `dpotrf` of an SPD matrix, best of five below order 2048 and
best of three at 2048 and 4096:

| order | seconds |
| ---: | ---: |
| 64 | 8e-6 |
| 128 | 3.2e-5 |
| 256 | 1.57e-4 |
| 512 | 1.054e-3 |
| 1024 | 6.932e-3 |
| 2048 | 0.046197 |
| 4096 | 0.288433 |

Filling and factoring the squared-exponential joint matrix (length `l = 1`,
jitter `1e-10` on the joint diagonal):

| geometries | d | rows | fill s | factor s |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 6 | 280 | 0.000268 | 0.000200 |
| 64 | 6 | 448 | 0.000279 | 0.000694 |
| 128 | 6 | 896 | 0.001953 | 0.004670 |
| 32 | 21 | 704 | 0.000430 | 0.002391 |
| 64 | 21 | 1408 | 0.007133 | 0.016683 |
| 128 | 21 | 2816 | 0.025773 | 0.107294 |
| 32 | 69 | 2240 | 0.017985 | 0.057901 |
| 64 | 69 | 4480 | 0.084090 | 0.366490 |

A few hundred geometries at `d = 69` is an order-4480 factor, about a
third of a second. The 280-row dimer quoted in the performance note is
0.2 ms.

## Random Fourier features

Rahimi and Recht (NeurIPS 2007) draw frequencies from the spectral measure
and replace the kernel with a Monte Carlo inner product. The error is
`O(1/sqrt(F))` in the feature count (Sutherland and Schneider, UAI 2015).
Dao, De Sa and Ré (NeurIPS 2017) replace the draw with Gaussian quadrature.
Mutný and Krause (NeurIPS 2018) keep that quadrature cheap when the kernel
is a sum over coordinates. Sexpat is a product over pair coordinates, so
the product quadrature is the one that reproduces it, and its feature count
is exponential in dimension.

Points were placed on a path `x_0 = 0.15 i` with `N(0, 0.02)` noise on the
other coordinates, which is the shape of a band rather than a Gaussian
cloud in 69 dimensions (a cloud underflows the kernel and makes a relative
error meaningless). The timed build is the energy feature map and the
`F x F` normal equations. Derivative features cost more to form and do not
shrink the `F^3` factor. Absolute errors are over 64 random pairs.

| n | d | F | build s | energy factor s | max abs error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 6 | 256 | 0.001187 | 4e-6 | 0.1182 |
| 40 | 69 | 256 | 0.001821 | 4e-6 | 0.0802 |
| 128 | 21 | 1024 | 0.09137 | 3.4e-5 | 0.0749 |
| 128 | 69 | 1024 | 0.08923 | 3.1e-5 | 0.0661 |
| 256 | 69 | 1024 | 0.1985 | 0.001029 | 0.0834 |
| 40 | 6 | 4096 | 0.6841 | 4e-6 | 0.0245 |
| 64-scale joint, see above | 69 | 4480 rows | | 0.3665 | exact |
| 256 | 69 | 4096 | 4.042 | 0.001029 | 0.0432 |

`F = 1024` can be faster than the 0.37 s joint factor and is still wrong
by several hundredths on a unit kernel. `F = 4096` is slower than that
factor and the absolute error is still 0.02 to 0.05. No measured point is
both faster than the joint factor and accurate. Energy-only Cholesky at
these `n` is microseconds, so the energy feature map never wins on time
either.

Quadrature Fourier features in one dimension, Gauss–Hermite nodes, same
kernel, relative error on `r in [-2, 2]` (41 points) and at `r = 0.5`:

| nodes | features in 1D | max rel on [-2, 2] | rel at 0.5 | features in 6D |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 21.22 | 4.3e-5 | 2.62e5 |
| 8 | 16 | 0.262 | < 5e-7 | 1.68e7 |
| 16 | 32 | < 5e-7 | < 5e-7 | 1.07e9 |
| 32 | 64 | < 5e-7 | < 5e-7 | 6.87e10 |

Sixteen nodes are enough in one dimension. The product that matches a
6-dimensional factor already has a billion features. `d = 21` and `d = 69`
are not representable that way. An additive quadrature would be a different
kernel than Sexpat.

## Toeplitz FFT and KISS-GP

Wilson and Nickisch (ICML 2015) interpolate onto a grid whose stationary
kernel is Toeplitz or Kronecker, then multiply by FFT. Chan and Ng (SIAM
Review 38, 1996) is the Toeplitz conjugate-gradient background. A 1D
squared-exponential Toeplitz matvec by a radix-2 embedding matched the
dense matvec to the recorded residual (below `5e-7`):

| n | dense matvec s | FFT matvec s | Cholesky s |
| ---: | ---: | ---: | ---: |
| 128 | 7e-6 | 6e-6 | 3.7e-5 |
| 512 | 1.76e-4 | 2.6e-5 | 5.912e-3 |
| 2048 | 2.567e-3 | 1.30e-4 | 0.09531 |
| 8192 | 0.04113 | 7.70e-4 | not timed |

The FFT matvec wins from a few hundred grid points, and at `n = 2048` one
factor costs about as much as 700 matvecs. That comparison is for a 1D
grid. Training geometries are not a grid, and a grid with two points per
axis in 21 dimensions is two million inducing points before any derivative
block. KISS-GP does not apply to these sets.

## Multipole and Barnes–Hut

Greengard and Rokhlin (J. Comput. Phys. 73, 1987) and Barnes and Hut
(Nature 324, 1986) cluster long-range sums. Greengard and Strain (SIAM J.
Sci. Stat. Comput. 12, 1991) do this for the Gaussian in low dimension.
Chen, Wang and Anitescu (SIAM J. Sci. Comput. 36, 2014) give a Matérn tree
code and report that it beats direct summation from about 8,000 points in
their setting; at a tolerance of `1e-10` and `n = 16384` their expansion
was not used at all.

A 3D Barnes–Hut monopole for `exp(-||r||^2)`, opening angle `theta`,
against a direct matvec:

| n | theta | tree s | direct s | relative L2 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 0.5 | 3.69e-4 | 3.19e-4 | 0.967 |
| 256 | 0.15 | 4.93e-4 | 3.24e-4 | 0 |
| 1024 | 0.5 | 3.868e-3 | 5.288e-3 | 0.992 |
| 1024 | 0.15 | 8.206e-3 | 5.156e-3 | 0.992 |
| 4096 | 0.5 | 0.02960 | 0.08319 | 0.998 |
| 4096 | 0.15 | 0.1211 | 0.08094 | not finite |

`theta = 0.5` is faster only at `n = 4096`, with a relative residual near
1. Tightening the angle either falls back to a slower direct sum
(`n = 256`, residual 0) or stays wrong (`n = 1024`). The `n = 4096`,
`theta = 0.15` residual was not finite and the tree was slower. There is
no accurate crossover at or below a few thousand points in three
dimensions, and the training dimension is 6 to 69, where a multipole
acceptance test does not fire usefully. This matches the regime Chen, Wang
and Anitescu measured, which starts in the thousands and fails at tight
tolerances even then.

## Sollya minimax for exp

Chevillard, Joldeş and Lauter (ICMS 2010) describe Sollya. The certified
sup-norm is the algorithm of Chevillard, Harrison, Joldeş and Lauter
(Theoret. Comput. Sci. 412, 2011), exposed as `supnorm`. Sollya 8 was built
from `https://gitlab.inria.fr/sollya/sollya` (the 8.0 tarball URL returned
404). The script is `bench/spectral/exp_minimax.sollya` and the transcript
is `bench/spectral/exp_minimax.out`.

On `[-ln 2 / 2, ln 2 / 2]`, `remez(1, n, I, 1/exp(x))` is the relative
minimax (Sollya manual: `f = 1` and weight `1/g` is relative error for
`g`). Coefficients were rounded to binary64 with `roundcoefficients`.
`supnorm` on the rounded polynomial:

| degree | certified relative upper bound |
| ---: | ---: |
| 8 | 7.745e-13 |
| 9 | 1.357e-14 |
| 10 | 3.048e-16 |

Degree 9 is above `1e-14`. Degree 10 is the first that passes. The composed
replacement is Cody–Waite reduction (`ln2` split into `0.6931471803691238`
and `1.9082149292705877e-10`) plus a Horner evaluation of those ten
coefficients and `ldexp`. On `2^20` arguments drawn as 70% in `[-2, 0]`,
20% in `[-8, -2]` and 10% in `[-40, -8]`, the maximum relative difference
from libm `exp` was `4.668e-16`, with 753600 results not bit-identical.
That is under `1e-14`. It is not faster.

Best of five, `2^20` calls: libm 0.004901 s, minimax 0.007376 s. Pairwise
assembly of 192 points in 21 dimensions, best of five:

| kernel | libm s | minimax s |
| --- | ---: | ---: |
| squared exponential | 0.000395 | 0.000566 |
| Matérn 5/2 radial block | 0.000260 | 0.000347 |
| Matérn 3/2 radial factor | 0.000235 | 0.000324 |

The assembly time rose on every kernel. The polynomial was not adopted.
`gpr::numerics::exp` remains the correctly rounded core-math function, and
the SIMD kernel remains Highway `Exp`. A degree-10 polynomial that loses
to libm would not replace either.

Diagonal Padé approximants were also formed. Sollya's `infnorm` on the
rational relative error returned upper bounds near `1e-8` because the
quotient is not treated as a polynomial, so those bounds do not certify
`1e-14`. They were not timed for adoption.

## Spectral band

A double-ended search in this tree relaxes discrete images through
rgsaddle (`gpr/neb/RgsaddleBandEngine.h`: `bandCreate`, `bandStep`,
`bandSetPositions`). The public band API has no Chebyshev or Fourier
coefficient vector. Putting the string update in gpridge would reimplement
a path algorithm that belongs in rgsaddle. The request is in
`docs/dev/upstream-requests.md`.

The literature does not suggest a shorter band. E, Ren and Vanden-Eijnden
(J. Chem. Phys. 126, 164103, 2007) evolve a string and discretize it into
images. Ren (Commun. Math. Sci. 1, 2003) raises the order of the tangent
with ENO and still uses nodes. Sheppard, Terrell and Henkelman (J. Chem.
Phys. 128, 134106, 2008) find the saddle with a climbing image and a short
chain; a fine path is cheaper to grow by descending from the saddle.
Trefethen (Spectral Methods in MATLAB, SIAM, 2000) is the truncation
statement used here.

On 256 Chebyshev–Lobatto nodes, truncating the series and measuring the
max error at the nodes:

| path | degree for 0.01 Å | error at degree 18 |
| --- | ---: | ---: |
| 2 Å stretch plus `0.3 sin(pi s)` | 2 | 0 (below 5e-7) |
| same stretch plus a Gaussian bump of height 0.8 Å and width 0.03 | 42 | 0.203 Å |

The publication argv uses 18 images. A saddle localized in the path
parameter is not represented to 0.01 Å by 18 Chebyshev modes. A spectral
replacement of the discrete band would not shorten it.

## Decision

Nothing was wired into the shared search path. There is no before/after
pair of cell runs for an adopted change, and no fail-before test, because
there is no behavior change to lock. The publication argv already turns
HS-SVD off and does not request random features; these timings are why
that stays the case.

## References

- Barnes, J. and Hut, P. A hierarchical O(N log N) force-calculation algorithm. Nature 324, 446–449 (1986).
- Chan, R. H. and Ng, M. K. Conjugate gradient methods for Toeplitz systems. SIAM Review 38(3), 427–482 (1996). doi:10.1137/S0036144594276474
- Chen, J., Wang, L. and Anitescu, M. A fast summation tree code for Matérn kernel. SIAM J. Sci. Comput. 36(1), A289–A309 (2014). doi:10.1137/120903002
- Chevillard, S., Joldeş, M. and Lauter, C. Sollya: an environment for the development of numerical codes. ICMS 2010, LNCS 6327, 28–31.
- Chevillard, S., Harrison, J., Joldeş, M. and Lauter, C. Efficient and accurate computation of upper bounds of approximation errors. Theoret. Comput. Sci. 412(16), 1523–1543 (2011). doi:10.1016/j.tcs.2010.11.052
- Dao, T., De Sa, C. and Ré, C. Gaussian quadrature for kernel features. NeurIPS 2017.
- E, W., Ren, W. and Vanden-Eijnden, E. Simplified and improved string method for computing the minimum energy paths in barrier-crossing events. J. Chem. Phys. 126, 164103 (2007). doi:10.1063/1.2720838
- Greengard, L. and Rokhlin, V. A fast algorithm for particle simulations. J. Comput. Phys. 73, 325–348 (1987).
- Greengard, L. and Strain, J. The fast Gauss transform. SIAM J. Sci. Stat. Comput. 12(1), 79–94 (1991). doi:10.1137/0912004
- Henkelman, G., Uberuaga, B. P. and Jónsson, H. A climbing image nudged elastic band method for finding saddle points and minimum energy paths. J. Chem. Phys. 113, 9901–9904 (2000). doi:10.1063/1.1329672
- Mutný, M. and Krause, A. Efficient high dimensional Bayesian optimization with additivity and quadrature Fourier features. NeurIPS 2018.
- Rahimi, A. and Recht, B. Random features for large-scale kernel machines. NeurIPS 2007.
- Ren, W. Higher order string method for finding minimum energy paths. Commun. Math. Sci. 1(2), 377–384 (2003). doi:10.4310/CMS.2003.v1.n2.a10
- Sheppard, D., Terrell, R. and Henkelman, G. Optimization methods for finding minimum energy paths. J. Chem. Phys. 128, 134106 (2008). doi:10.1063/1.2841941
- Solin, A. and Särkkä, S. Hilbert space methods for reduced-rank Gaussian process regression. Stat. Comput. 30, 419–446 (2020). doi:10.1007/s11222-019-09886-w
- Sutherland, D. J. and Schneider, J. On the error of random Fourier features. UAI 2015.
- Trefethen, L. N. Spectral Methods in MATLAB. SIAM (2000).
- Wilson, A. and Nickisch, H. Kernel interpolation for scalable structured Gaussian processes (KISS-GP). ICML 2015.
