# Malonaldehyde instanton at 100 K, run 9

This file records run 9.
Run 10 replaces its acceptance bar, its finite-difference Hessians and its charge accuracy.
The run 10 record is run10/REPORT.md.

The certified rate is kappa = 7.501983 x 10^2.
The relative error is 1.821 x 10^-8.
The acceptance test passes.

The acceptance bar is the half-width of the reference rate, (kappa_high - kappa_low) / (2 kappa_mid).
On this orbit the last two distinct path rates are the K = 28 value and the K = 56 value.
Their half-width is 2.941 x 10^-7.
The remainder of ln kappa adds three pieces.
The mode tail is 3.056 x 10^-10.
The grid tail is 1.096 x 10^-8.
The path tail is 6.951 x 10^-9.
The three pieces sum to 1.821 x 10^-8.
The sum sits under the half-width, so the certificate passes.

The 150 K half-width is 1.402 x 10^-8.
The 300 K half-width is 7.279 x 10^-9.
Both half-widths use the formula above on the analytic-gradient ladder.
The ladder is stored in data/h2h-analytic.json and quoted in the polish constants note.
This repository does not contain that file.
The 100 K half-width above uses this run's path rates in the same formula.

## Path tail

The K = 112 rung starts from the K = 56 coefficients with zeros appended, the same path.
Its true residual is 3.34 x 10^-7, 232 times the K = 56 residual of 1.44 x 10^-9.
At K = 112 the residual also tests the 56 cosine modes above the K = 56 section.
The K = 56 solve leaves those modes free.
The residual sits under the run 9 tolerance of 10^-6, so Newton took no step.
The K = 112 rung kept the K = 56 path unchanged.
The surrogate path has the same K = 112 residual, 3.34 x 10^-7, against 1.69 x 10^-7 at K = 56.
The path tail is the K = 28 to K = 56 remainder, 6.95 x 10^-9.
That path tail, the mode tail and the grid tail are the sum above.

The K = 112 doubling evaluated the residual before building a Jacobian.
The rung bought 450 gradients and no Hessian.
The cumulative direct count is 21202 gradients and 356 Hessians.

## Grid signs

The signed steps in ln kappa here use self-consistent-charge accuracy 0.001 and 56 modes.
In order they are +5.81 x 10^-9, -1.31 x 10^-8, +6.41 x 10^-8 and -2.16 x 10^-8.
Those steps cross grids of 224, 448, 896, 1792 and 3584 points.
The signs alternate.
The magnitudes do not shrink by a fixed ratio.
The series is a noise floor.
The closing step, from 1792 points to 3584 points, supplies the grid tail of 1.096 x 10^-8.
The 3584-point sample is in the log.

The accuracy 0.01 ladder in the run 8 handoff has signed steps -2.42 x 10^-7, -1.46 x 10^-7 and +8.04 x 10^-8.
The last of those steps flips sign.
The saddle gradient norm is 4.84 x 10^-6 at accuracy 1.
The saddle gradient norm is 3.11 x 10^-7 at accuracy 0.1.
The saddle gradient norm is 1.71 x 10^-8 at accuracy 0.01.
The saddle gradient norm is 6.25 x 10^-9 at accuracy 0.001.
The Newton tolerance is 10^-6.
Accuracy 0.001 brings the 448-to-896 step from 1.46 x 10^-7 down to 1.31 x 10^-8.
That step then sits under the half-width.

## Search cost

Gradient counts are cumulative.
The direct row sum is 46.07 s.
The direct search total is 47.08 s.
The difference of 1.01 s sits outside the rungs.

| K | Direct seconds | Direct gradients | Direct moved | GP seconds | GP fit seconds | GP gradients |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1.85 | 865 | yes | 1.50 | 0.47 | 345 |
| 4 | 5.56 | 3448 | yes | 11.54 | 9.57 | 633 |
| 8 | 8.48 | 7358 | yes | 42.20 | 1.37 | 14345 |
| 14 | 7.24 | 10722 | yes | 16.58 | 9.61 | 15447 |
| 28 | 7.28 | 14085 | yes | 15.67 | 10.56 | 15960 |
| 56 | 15.16 | 20752 | yes | 2.69 | 0.01 | 16186 |
| 112 | 0.51 | 21202 | no | 39.09 | 38.59 | 16411 |

The direct search uses 1.29 times the gradients of the surrogate search, 21202 against 16411.
The surrogate search takes 2.75 times the wall time of the direct search, 129.26 s against 47.08 s.
No speedup is claimed.
The K = 112 fit takes 38.6 s of a 39.1 s stage.
The K = 8 stage takes 42.2 s.
Fit and refactor time is most of the surrogate wall.

## Two orbits

The certificate is the direct orbit at 56 modes and 3584 grid points.
The surrogate coefficients, evaluated on that same section, differ in ln kappa by 6.87 x 10^-8.
The kinetic lengths differ by a relative 1.94 x 10^-8.
The logarithm gap sits inside the half-width.
The surrogate rate lies in the same enclosure.

## Step length

The logged sigma_now and sigma_max are the same bead posterior standard deviation.
On this run that deviation runs from 3.9 x 10^-4 to 5.0 x 10^-2.
An image standard deviation would multiply the bead value by the weight sum.
The weight sum equals beta, 3.158 x 10^3.
The step is unscaled.
The line search accepts a trial only when the true residual falls by more than the square root of machine epsilon.

## Hardware

The machine is an Intel Xeon, family 6, model 207, stepping 2.
It has 8 cores and one thread per core, at 2400 MHz, with BogoMIPS 4800.
The hypervisor is the Kernel-based Virtual Machine.
Caches are L1d 384 KiB, L1i 256 KiB, L2 16 MiB and L3 320 MiB.
Memory is 47.1 GiB.
The kernel is Linux 6.12.94+.
The interpreter is CPython 3.12.3 with NumPy 2.5.4.
OpenMP, OpenBLAS, MKL and NumExpr each use one thread.

## Reproduction

From the repository root:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 python3 bench/instanton_gp/run9_case.py
```

The driver self-check and the run 7 self-check both passed in this tree.
The transcript is run9/logs/run.txt.
The half-width and the pass flag are in run9/logs/summary.json.
