# GP Gram scaling, and the structure that survives it

The 21-image memo is right about the path it measured, and it does not survive as a compression of the matrix gpridge factors. On a single reaction path the inverse-distance cloud really is low dimensional, and a fine band does become redundant in the bare kernel. The solver factors the Jacobi-conditioned joint Gram. Every such Gram that was diagonalized, from 40 rows up to 7872, has trace rank equal to its row count at the project's \(10^{-8}\) trace tolerance. No candidate that keeps that solve, or moves it only by the nugget's own stability budget \(\sqrt{\varepsilon}\), is faster.

No surrogate code was changed. The four candidates fail before a search gate: the fast border update moves the solve by about \(6\times 10^{-2}\), the exact diagonal repair is about nine times slower than a refactor, pivoted Cholesky does not drop rank, and a Woodbury tail at the bare trace rank misses the solve by \(10^{-3}\).

## What was measured

The kernel is the squared exponential on inverse distances, one length per element pairtype. The length is the standard deviation of that pairtype on the reference path. A pairtype that does not move is dropped. Trace rank is the smallest \(k\) whose eigenvalues sum to \((1-10^{-8})\) of the trace, the tolerance in `DerivativeSKI` / `DSkipProduct`. Relative ranks count eigenvalues above \(10^{-4}\) and \(10^{-8}\) of the largest. The effective dimension is the PCA count holding 99% of feature variance, the memo's definition.

The principled nugget is the one production folds into the diagonal (`Helpers.h`, `computePrincipledNugget` called with `d = 0` and `gradient_enhanced = false`):

\[
\eta = N / (1/\sqrt{\varepsilon} - 1), \qquad 1/\sqrt{\varepsilon} \approx 6.71\times 10^{7}.
\]

\(N\) is the joint row count. The stability budget used below is \(\sqrt{\varepsilon} \approx 1.49\times 10^{-8}\), the half-digit target written next to `principledKappaMaxDefault`. Spectra of \(K\) and of the unit-diagonal correlation are invariant to the learned signal variance. The absolute likelihood and jitter shifts in `makeGpSetup` (\(10^{-4}+10^{-4}\)) are not; they are a separate diagonal in raw energy units and are not used as a rank cutoff here.

The 44 published cells were repeated at 21 images. The maximum absolute difference from `nufft-ranks.json` on scalar trace rank, PCA count, joint trace rank and the joint \(10^{-4}\) count is 0.

Three size extensions sit outside that file:

- Transition1x's parent set (Grambow ωB97X-D3 endpoints) tops out at 23 atoms. The five 23-atom reactions and one 21-atom reaction were measured on the reactant–product line. Transition1x does not contain a molecule larger than Birkholz grignard (37 atoms).
- Staggered alkanes, tetrahedral angle \(\arccos(-1/3)\), C–C \(1.526\) Å, C–H \(1.094\) Å, from C8 (26 atoms) to C86 (260 atoms). A 128-geometry active set on C86 is \(128\times(1+780)=99968\) joint rows.
- The same alkanes with one- and two-gauche defects, an off-path active set. Conformers closer than \(0.9\) Å in any pair were rejected as steric overlaps.

Joint spectra were computed up to 7872 rows (oxirane, 96 images). The dense \(10^{5}\)-row Gram is 80 GB and was not formed.

![Scalar rank against band length](out/scalar_rank_vs_band.png)

![Joint rank against band length](out/joint_rank_vs_band.png)

![Scalar rank against training-set size](out/scalar_rank_vs_train.png)

![Rank against atom count](out/rank_vs_atoms.png)

![Factor time](out/crossover_time.png)

## What holds

**On a 21-image path, the memo's picture is unchanged, including at the Transition1x ceiling and on alkanes past it.** PCA at 99% is 1–4 components on the 44 cells (median 3) and 2–4 on the six Transition1x endpoints. Alkane paths stay at 2 components from 26 to 260 atoms, with 325 to 33670 active features. Scalar trace rank on those 21-point paths is 16–21, not the feature dimension. Grignard remains the stiff joint Gram: bare trace rank 2217/2352, \(10^{-4}\) count 1810. Transition1x at 23 atoms is the same regime (bare trace rank 1049–1343 of 1470, conditioned trace rank 1470). One of those five, `t1x_011678`, has a bare joint \(10^{-4}\) count of 8 because its condition is \(10^{306}\); the trace rank is still 1338. Relative cutoffs are unstable once the dynamic range exceeds double. The trace rank is the stable one.

**Refining the band makes the bare kernel redundant. The conditioned joint Gram does not follow.** HCN's bare joint trace rank rises from 63 at 21 images to 85 at 96 images and stays 85 at 128 images (1280 rows). Its scalar trace rank saturates at 31. Oxirane's bare joint fraction falls from 0.913 (1572/1722) at 21 images to 0.553 (4354/7872) at 96 images. Grignard falls from 0.943 (2217/2352) to 0.779 (4190/5376) at 48 images, and its scalar rank at the 128-geometry cap is 69/128. An alkane path is more extreme: C86, 33670 features, scalar trace rank 24 at 128 images.

The matrix production factors is the Jacobi correlation plus \(\eta I\). Its trace rank equals the row count in every Gram that was diagonalized:

| system | images | rows | bare trace rank | conditioned trace rank | Jacobi condition |
|---|---:|---:|---:|---:|---:|
| 01_hcn | 128 | 1280 | 85 | 1280 | \(1.07\times 10^{7}\) |
| 16_oxirane | 21 | 1722 | 1572 | 1722 | \(6.55\times 10^{5}\) |
| 16_oxirane | 96 | 7872 | 4354 | 7872 | \(6.75\times 10^{5}\) |
| 11_grignard | 21 | 2352 | 2217 | 2352 | \(3.68\times 10^{5}\) |
| 11_grignard | 48 | 5376 | 4190 | 5376 | \(3.71\times 10^{5}\) |
| alkane C16 | 21 | 3171 | 2207 | 3171 | \(4.75\times 10^{5}\) |

The conditioned \(10^{-8}\) relative count is the same full row count. The nugget's floor carries more than \(10^{-8}\) of the trace, so the project's own tolerance keeps every mode. Jacobi conditions sit between \(3.7\times 10^{5}\) and about \(1.5\times 10^{7}\), under the cap \(6.71\times 10^{7}\). The bare and the folded matrices still have conditions past \(10^{300}\); that is a scale mismatch between energy and force diagonals, and the Cholesky the code runs is stable in the Jacobi metric (`chol(DAD) = D chol(A)`), not in the 2-norm of the folded matrix.

**Leaving the path puts the rank back.** A gauche-defect cloud on C16–C86 has PCA counts 35–58 and scalar trace rank equal to the number of conformers (64/64). The 1–4 component statement is a property of one reaction coordinate. An active set that has moved off that coordinate does not inherit it. C8 produced 44 clash-free defect conformers rather than 64; those 44 are full scalar rank with PCA count 25.

**Tensor-train cuts still track the cut.** At 21 images the derivative-span trace ranks match the memo: oxirane 4, 24, 210, 499 at cuts 1, 4, 16, 37; grignard 8, 41, 221, 556. The bond dimension is the cut, not a constant in the tens.

## Crossover, and whether a gpridge run reaches it

Times are one OpenBLAS `potrf` against a border update that reuses the leading factor, and against LAPACK `dpstrf`. The Gram is the folded principled matrix plus a shift of \(n\varepsilon\max(\mathrm{diag})\), LAPACK's pivot scale, so the roundoff-indefinite folded matrix has a Cholesky. Every method factors that same matrix.

| system | rows | dense potrf | border append | added rows | dpstrf |
|---|---:|---:|---:|---:|---:|
| 03_h2co | 416 | 0.106 s | 0.0047 s | 13 | 0.040 s |
| 16_oxirane | 1968 | 0.041 s | 0.0058 s | 82 | 0.093 s |
| 16_oxirane | 3936 | 0.277 s | 0.0087 s | 82 | 0.244 s |
| 16_oxirane | 5248 | 0.581 s | 0.014 s | 82 | — |
| 11_grignard | 3584 | 0.241 s | 0.010 s | 112 | 0.203 s |
| 11_grignard | 7168 | 1.385 s | 0.040 s | 112 | — |

The border update is already faster once the joint Gram is a few hundred rows, and it is about 30–40 times faster at the profiled oxirane size. It does not reduce memory: the factor is still \(8N^{2}\) bytes (411 MB at 7168 rows, about 1.6 GB at grignard's 128-geometry cap of 14336 rows, 80 GB at \(10^{5}\) rows).

That border update is the exact Cholesky step only when the leading principal submatrix is unchanged. \(\eta\) is proportional to \(N\), so every old diagonal changes when one geometry is appended. `try_serial_append` in `Decompose.cpp` returns false whenever `principled_nugget_` is set, which is the production default. Reusing the old factor against the new \(\eta\) changes the solve, on a random right-hand side and on the bottom eigenvector, by

| system | rows | \(\Delta\eta\) | relative solve error |
|---|---:|---:|---:|
| 01_hcn | 170 | \(1.5\times 10^{-7}\) | \(6.36\times 10^{-2}\) |
| 16_oxirane | 1394 | \(1.2\times 10^{-6}\) | \(6.03\times 10^{-2}\) |
| 11_grignard | 1904 | \(1.7\times 10^{-6}\) | \(5.82\times 10^{-2}\) |

against a budget of \(1.49\times 10^{-8}\).

Repairing the diagonal exactly is one rank-one Cholesky update per row. Against an unblocked factorization of the same family, that refresh takes 7.8, 8.5, 8.6 and 9.4 times as long at orders 256, 512, 1024 and 1536. The ratio does not fall with \(n\). There is no size at which the exact repair becomes the faster algorithm.

Pivoted Cholesky, stopped at `LowRankCholesky`'s rule (largest residual pivot \(\le 10^{-8}\) of the trace) and again at \(\eta\) itself, returns full rank: 170/170, 1394/1394, 1904/1904. The reconstructed solve matches the dense solve to \(10^{-10}\)–\(10^{-11}\) because nothing was dropped. `dpstrf` is slower than `potrf` at 1968 rows (0.093 s against 0.041 s) and comparable at 3936 (0.244 s against 0.277 s). It stores the same triangle. It does not cross below dense on both time and memory.

A Woodbury solve that keeps the correlation's \(10^{-8}\) trace rank and replaces the tail by \(\eta I\) was timed by its error, which is the quantity that decides whether the tail is rounding:

| system | images | rows | correlation trace rank | fraction | relative solve error |
|---|---:|---:|---:|---:|---:|
| 16_oxirane | 64 | 5248 | 3525 | 0.672 | \(1.74\times 10^{-3}\) |
| 16_oxirane | 96 | 7872 | 4434 | 0.563 | \(7.43\times 10^{-4}\) |
| 11_grignard | 48 | 5376 | 4224 | 0.786 | \(1.88\times 10^{-3}\) |

The error is still four to five orders above \(\sqrt{\varepsilon}\) at 7872 rows. The fraction on oxirane is 0.56 there. The 128-geometry cap on oxirane is 10496 rows, and on grignard 14336. The profiled oxirane factor, 58 geometries and 4756 joint rows, sits between the 3936- and 5248-row measurements, where the bare fraction is 0.73–0.66 and the conditioned rank is full. The farthest-point hyperparameter subset (`fps_history` 10) is 820 joint rows on oxirane and is full scalar rank. Real runs reach the inexact border-update crossover. They do not reach a rounding-safe low-rank crossover, and the \(10^{5}\)-row cap is reached only by a molecule of about 260 atoms, whose path scalar rank is 24 and whose joint Gram was not formed.

## Candidates

Each candidate was required to keep the solve or to move it by at most \(\sqrt{\varepsilon}\). A pass would then have gone to the byte-identical 44-cell harness, or to Rohit's seeded perturbed repeats if the change was only rounding. None reached that stage.

**1. Incremental Cholesky as the active set grows by one geometry.** Fail. The fast border update, which is already implemented and already disabled, changes the solve by \(6\times 10^{-2}\). The exact diagonal repair is slower than refactoring by a factor of about nine at every order measured, so it also fails a wall test. No search was run.

**2. Pivoted or rank-revealing factorization of the near-dependent images.** Fail. On the Jacobi matrix the nugget already bounds the condition, between \(3.6\times 10^{5}\) and \(1.0\times 10^{7}\) on the three systems, and the trace rank is the full row count. Pivoting drops nothing. Full `dpstrf` is not consistently faster than `potrf` and uses the same memory, so there is no wall reduction to take to the harness. The bare Gram's double-overflow condition is real and is already handled by the nugget; it is not a rank the variance solve is allowed to discard. The \(10^{-4}\) relative count of the conditioned spectrum is lower (2610/5248 on oxirane at 64 images, 3508/5376 on grignard at 48), and dropping those modes is the Woodbury error above, \(10^{-3}\).

**3. PCA of the features for the farthest-point subset.** Fail. At the production history \(m=10\), hcn and oxirane select the identical index set. Grignard's selected clouds differ by a scaled-feature Hausdorff distance of 0.105, butadiene by 0.016, claisen by 0.37, hydro by 0.55. The subset still has 10 geometries, so the Gram order does not change and the factor cannot get cheaper. The 128-image paths need 1–5 principal components for 99% of feature variance, against hundreds of inverse distances. That effective dimension describes the cloud. It does not describe the kernel, and at \(m=128\) both selectors return every point.

**4. Woodbury on the bare trace rank.** Fail. Relative solve errors are \(1.74\times 10^{-3}\), \(7.43\times 10^{-4}\) and \(1.88\times 10^{-3}\). The tail the nugget is there to keep is visible in the posterior at that level.

## Files

| file | sha256 |
|---|---|
| `out/band_length.csv` | `26ca755cf2318188c94e3ca29ac8ac86c8139788b865f311ae0ed5f0642270fa` |
| `out/candidates.csv` | `ee1bacbc09a1874cca5f47d9d6e0a6b3de66ff40caf4ae78d5ce28186d91bc55` |
| `out/crossover.csv` | `274127aed4bc66094dc3550ccf8e3b65e279a41831e416d03431329df1a3d055` |
| `out/fps_subset.csv` | `f1d1a6c1f5022b184f0502a98f931733126a4a2c31639ac2abd39b4419725949` |
| `out/molecule_size.csv` | `47728744c0d35a19a2acb32d5c6e1fb7c7656f93daa596a2bf57002107bffcbc` |
| `out/rank1_refresh.csv` | `66347033609148715a75165b3ad171182669f7cc076bc4061a43861b942be633` |
| `out/t1x_size.csv` | `d5b8c3572f0305a0e21567f09af8ba7407a093ea741edb00cf20a1fe13cf5aaf` |
| `out/train_size.csv` | `5a7e1f16b823066ef7c86947fb2240e1e0532fbd619b80a50400dccdec6b9efd` |
| `out/tt_ranks.csv` | `d64703a86fba82c0d18b23c38ee0159bb4fee7f875c16a4c750c8d64a5eebd7e` |
| `out/crossover_time.png` | `66f58c5a11eeb123b2d28aab516612f9c9f2824cf5f0f5d5734660cbb70bc7c1` |
| `out/joint_rank_vs_band.png` | `1bd9642f8bdb3d2846eaabfc54d9594c415447d49d36ffb7c721b511faefc8fd` |
| `out/rank_vs_atoms.png` | `bc5e0d3340db4170565fd5ea1e477f7c095fc6a9bbc8a1aa78748bca4829e933` |
| `out/scalar_rank_vs_band.png` | `38c47797fa16fe9ef876905108f09f59654506e77d3e60f9d179961ca0e1e750` |
| `out/scalar_rank_vs_train.png` | `49a67a1345e65a72badc50cd20ff1d26fef2b30bf03da1a51902ddf7f18ea1b7` |

`measure_scaling.py` is the 44-cell, alkane and factor measurement. `measure_t1x.py` reads the Grambow endpoint archive. `rank1_chol.c` is the unblocked diagonal-refresh timing.
