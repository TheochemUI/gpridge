# Malonaldehyde instanton at 100 K, run 9

This is the run 9 record. run10/REPORT.md replaces its acceptance bar, its finite-difference Hessians and its charge accuracy.

The certified rate is kappa = 7.501983e2.
The relative error is 1.821e-8.
The acceptance test passes.

The acceptance bar is the half-width of the reference rate, (kappa_high - kappa_low) / (2 kappa_mid).
On this orbit the last two distinct path rates are the K = 28 value and the K = 56 value.
Their half-width is 2.941e-7.
The remainder of ln kappa adds three pieces.
The mode tail is 3.056e-10.
The grid tail is 1.096e-8.
The path tail is 6.951e-9.
The three pieces sum to 1.821e-8.
The sum sits under the half-width, so the certificate passes.

The 150 K half-width is 1.402e-8.
The 300 K half-width is 7.279e-9.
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

At self-consistent-charge accuracy 0.001 the signed steps in ln kappa, at 56 modes, run +5.81e-9, then -1.31e-8, then +6.41e-8, then -2.16e-8.
Those steps cross grids of 224, 448, 896, 1792 and 3584 points.
The signs alternate.
The magnitudes do not shrink by a fixed ratio.
The series is a noise floor.
The closing step, from 1792 points to 3584 points, supplies the grid tail of 1.096e-8.
The 3584-point sample is in the log.

The accuracy 0.01 ladder in the run 8 handoff has signed steps -2.42e-7, -1.46e-7 and +8.04e-8.
The last of those steps flips sign.
The saddle gradient norm is 4.84e-6 at accuracy 1.
The saddle gradient norm is 3.11e-7 at accuracy 0.1.
The saddle gradient norm is 1.71e-8 at accuracy 0.01.
The saddle gradient norm is 6.25e-9 at accuracy 0.001.
The Newton tolerance is 1.0e-6.
Accuracy 0.001 brings the 448-to-896 step from 1.46e-7 down to 1.31e-8.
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

The gradient ratio on this run is 21202 / 16411 = 1.29.
The wall ratio is 129.26 s / 47.08 s = 2.75.
The surrogate search is the slower of the two.
The K = 112 fit takes 38.6 s of a 39.1 s stage.
The K = 8 stage takes 42.2 s.
Fit and refactor time is most of the surrogate wall.

On the earlier accuracy 0.01 log, a direct search that returned once the padded orbit was already under the tolerance would have spent 33041 gradients against 5441.
The quotient 33041/5441 is 6.07, the 6.1 named from that pair.
The wall ratio there was 90.9 s / 76.3 s = 1.19.
The quotient 45416/5441 counts a K = 112 rung of empty Hessian purchases.
This report uses the measured rerun above.
This rerun changed the saddle Hessian and the charge accuracy, so its counts replace that earlier accounting.

## Two orbits

The certificate is the direct orbit at 56 modes and 3584 grid points.
The surrogate coefficients, evaluated on that same section, differ in ln kappa by 6.87e-8.
The kinetic lengths differ by a relative 1.94e-8.
The logarithm gap sits inside the half-width.
The surrogate rate lies in the same enclosure.

## Step length

The logged sigma_now and sigma_max are the same bead posterior standard deviation.
On this run that deviation runs from 3.9e-4 to 5.0e-2.
An image standard deviation would multiply the bead value by the weight sum.
The weight sum equals beta, 3.158e3.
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
