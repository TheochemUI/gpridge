# Malonaldehyde instanton at 100 K, run 10

This file records run 10, which follows the review of run 9.
run9/REPORT.md keeps the run 9 record.

The surrogate rate is kappa = 726.298, or ln kappa = 6.5879602.
Its error budget is U = 1.48 x 10^-7 in ln kappa.
The bar is B = 2.77 x 10^-7, the error budget of a bead reference for the same system.
U is within B, and the rate is 4.95 x 10^-11 from the bead reference, so the run passes.
Against 10^-7, the bar of run 8, U fails.
The direct search uses 20.8 times the gradients of the surrogate search.
In one thread the surrogate search takes 3.99 times the wall time of the direct search, a median of 610 s against 153 s.
No speedup is claimed.

## Inputs

run10_inputs.py measures every input on the system, and run10/logs/inputs.json records them.
The charge accuracy is a = eta = 10^-6.
tblite scales every threshold of its self-consistent charge (SCC) cycle with a, so no property of the molecule enters.
The gradient noise comes from ECnoise at the saddle and at five beads of the run 9 orbit.
The beads sit at tau/beta = 0, 1/8, 1/4, 3/8 and 1/2.
At each of the six points all 729 components report a level.
The levels run from 3.80 x 10^-15 to 1.68 x 10^-12 Eh/Bohr.
delta = 1.68 x 10^-12 Eh/Bohr is the largest, at tau/beta = 1/4.
G5 = 122.6 Eh/Bohr^6 is the largest of the six fifth-derivative estimates, at the same bead.
The step h* = (11.25 delta / G5)^(1/5) = 2.74 x 10^-3 Bohr minimises the error bound of the five-point stencil.
At h* the truncation bound is 2.30 x 10^-10 Eh/Bohr^2.
That is a quarter of the noise bound of 9.18 x 10^-10, as at the minimum of any sum c h^4 + d / h.
The noise floor of the residual is rho = beta delta / sqrt(min m) = 1.23 x 10^-10.

Newton steps with the five-point Hessian at h* refine the stored saddle.
One step of 1.13 x 10^-8 Bohr takes the largest gradient component from 2.47 x 10^-9 to 2.53 x 10^-12 Eh/Bohr.
The next step would raise it to 3.19 x 10^-12 Eh/Bohr, so it is rejected.
At a = 10^-6 the stored geometry already lies 5.97 x 10^-7 Eh below the stored energy.
The Newton step moves the energy by 7.1 x 10^-15 Eh.

## Bead reference and bar

reference_ladder.py computes ln kappa with the half-ring bead instanton for N = 64 to N = 16384 beads, nine rungs.
N = 64 is the smallest power of two with beta omega_max / N <= 1, where beta omega_max = 45.4.
The observed orders of the rung differences rise from 1.946 to 2.000.
The R2 extrapolation removes the N^-2 and N^-4 terms.
Its steps are -6.03 x 10^-5, -1.13 x 10^-6, -1.84 x 10^-8, 2.82 x 10^-10, -2.22 x 10^-11 and 8.71 x 10^-11.
The last step is larger than the one before it, so the R2 sequence has reached its noise floor and the doubling stops.
The reference is the R2 value of the top three rungs, ln kappa = 6.5879602, or kappa = 726.2979.

The probes run at N = 16384.
Half the Hessian step moves ln kappa by +6.11 x 10^-9, and twice the step by -1.243 x 10^-7.
The charge accuracy a/10 moves it by -1.991 x 10^-8, and a/100 by -2.219 x 10^-8.
One more Newton step moves it by -2.33 x 10^-10.
Each probe term is the largest deviation of its kind.
The bar is the larger of the last two R2 steps plus 85/45 times the step, SCC and Newton terms together.
The R2 value is (64 L(4N) - 20 L(2N) + L(N)) / 45, and 85/45 is the sum of the magnitudes of its weights.
That sum is the most the extrapolation can amplify an error common to its rungs.
B = 8.71 x 10^-11 + (85/45)(1.243 x 10^-7 + 2.219 x 10^-8 + 2.33 x 10^-10) = 2.77 x 10^-7.
The spectral budget has six terms, and each ladder gets an equal share, T = B/6 = 4.62 x 10^-8.

## Choosing the bar

Run 8 required an error of at most 10^-7 in ln kappa.
That value was a fixed power of ten.
No property of the rate or of the system fixed it.
Run 9 replaced it with the half-width of its last two path rates.
That half-width came from the same path step that gave the path tail, so a worse-converged run got a looser bar.
Run 10 takes the bar from the bead reference.
The reference is a second discretisation of the same rate.
reference_ladder.py computes it from the same inputs before the spectral run starts.
The bar is the error budget of that reference, so the spectral rate cannot be tested against it more closely than B.

Against the run 8 bar, U = 1.48 x 10^-7 is above 10^-7.
The step term alone, 1.24 x 10^-7, is above it, and the run 8 budget had no step term.
The distance to the reference, 4.95 x 10^-11, is below 10^-7.

## Searches

Both searches start from the saddle and double K from 2 until a padded orbit passes on the nodes of rung 2K.
Both reach the top rung at K = 128.
The direct search spends 58475 gradients and the surrogate search 2817.
The seed costs 78 gradients in each.
The direct search spends 56592 gradients on five-point Hessians and 1805 on residuals.
The surrogate search spends 2671 on residuals and 68 on 17 Hessian-vector products at K = 8.
It computes no full Hessian.

| K | Direct Newton steps | Direct gradients | Surrogate Newton steps | Surrogate gradients | Training rows | Length search | Evaluations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seed | | 78 | | 78 | | | |
| 2 | 18 | 638 | 23 | 183 | 5 | Brent | 20 |
| 4 | 21 | 2303 | 19 | 242 | 14 | bracket end | 4 |
| 8 | 12 | 2056 | 15 | 730 | 31 | bracket end | 4 |
| 16 | 4 | 3728 | 8 | 296 | 64 | bracket end | 4 |
| 32 | 2 | 7214 | 5 | 389 | 129 | bracket end | 4 |
| 64 | 1 | 14189 | 2 | 386 | 191 | Brent | 43 |
| 128 | 1 | 28269 | 1 | 513 | 311 | Brent | 45 |
| all | 59 | 58475 | 73 | 2817 | | | |

The step columns count accepted Newton steps.
Training rows is the size of the surrogate's training set, fixed at the start of each rung.
The length search maximises the marginal likelihood over the kernel length at that start.
It takes a bracket end when the end beats the point one Brent width inside, and runs Brent's search otherwise.
The direct search is a chord Newton method.
Its Jacobian keeps the five-point Hessians of the first nodes of a rung until a step fails.
At K = 4 one step fails after four trials, at a residual of 1.68 x 10^-9.
The Hessians are then computed again at the current nodes, and the next step takes the residual to 7.32 x 10^-12.
At K = 8 one surrogate step fails after 19 trials, at a residual of 4.07 x 10^-5.
The search then evaluates one Hessian-vector product at each of the 17 nodes, 68 gradients.
The next step passes at alpha = 1.

At K = 128 Newton takes one step in each search.
The direct orbit ends at a residual of 2.35 x 10^-13 and the surrogate orbit at 2.73 x 10^-11.
Padded to K = 256, the direct orbit has residual 1.30 x 10^-11, under rho = 1.23 x 10^-10.
The padded surrogate orbit has residual 2.73 x 10^-11, the same as its K = 128 residual to five figures.
Both pass, so K = 128 is the top rung.

## Rate ladders

The surrogate rate is certified at K = 128, nq = 4096 and M = 256.
The section ladder at nq = 4096 runs M = 2 to 256.
Its last three steps are 5.65 x 10^-8, 7.57 x 10^-10 and -1.86 x 10^-11.
The sign changes, so the bound is the larger of the last two steps, 7.57 x 10^-10.
The grid ladder at M = 256 runs nq = 1024, 2048 and 4096.
Its steps are -8.14 x 10^-10 and +1.88 x 10^-10.
That is a noise floor, and its bound is the larger step, 8.14 x 10^-10.
The path ladder runs K = 16, 32, 64 and 128, all at the certified nq = 4096 and M = 256.
Its steps are 3.24 x 10^-5, 1.39 x 10^-7 and 2.60 x 10^-10.
They share a sign and contract with ratio r = 4.30 x 10^-3.
The bound is the geometric tail 2.60 x 10^-10 r / (1 - r) = 1.12 x 10^-12.
All three bounds are under T.

The direct rate is certified the same way.
Its path ladder at K = 128 has steps 3.24 x 10^-5, 1.40 x 10^-7 and -2.21 x 10^-11.
The sign changes, so its bound is 1.40 x 10^-7, over T.
The direct ladder therefore goes on to K = 256.
Newton takes no step there, because the padded K = 128 orbit already meets rho.
The K = 256 orbit is the K = 128 orbit with zeros appended, and its rate equals the K = 128 rate exactly.
From K = 32 to 256 the path ladder ends in the steps -2.21 x 10^-11 and 0.
Its bound is therefore 2.21 x 10^-11, the step from K = 64 to K = 128.
The direct rate is 3.36 x 10^-11 below the surrogate rate.

## Error budget

| Term | Source | Value |
| --- | --- | --- |
| section | M ladder at nq = 4096 | 7.57 x 10^-10 |
| grid | nq ladder at M = 256 | 8.14 x 10^-10 |
| path | K ladder at nq = 4096 | 1.12 x 10^-12 |
| step | rates at half and twice h* | 1.24 x 10^-7 |
| scc | rates at a/10 and a/100 | 2.22 x 10^-8 |
| orbit | one more Newton step, and the direct orbit | 3.70 x 10^-11 |
| U | sum | 1.48 x 10^-7 |

At half h* the rate changes by +5.93 x 10^-9 in ln kappa, and at twice h* by -1.243 x 10^-7.
The accuracy probe converges the saddle and the orbit again at each accuracy.
At a/10 ln kappa falls by 1.99 x 10^-8.
At a/100 the fall is 2.22 x 10^-8, the SCC term.
At both accuracies the orbit passes rho without a Newton step.
The orbit probe takes one more Newton step with true Hessians.
The residual falls from 2.73 x 10^-11 to 1.85 x 10^-13, and the largest node moves 3.09 x 10^-11 Bohr.
The rate changes by -3.70 x 10^-11 in ln kappa.
The direct orbit at K = 128 gives a rate 3.36 x 10^-11 below the surrogate rate.
The orbit term is the larger of the two, 3.70 x 10^-11.

U = 1.48 x 10^-7 is within B = 2.77 x 10^-7.
The rate minus the reference is -4.95 x 10^-11, within U + B = 4.25 x 10^-7.
The step and SCC terms make up 99 percent of U.
In kappa the budget is 726.3 x 1.48 x 10^-7 = 1.08 x 10^-4, under one unit of the third decimal place.
The rate is therefore quoted as kappa = 726.298.

Run 9 stopped each search once its residual fell under eta.
The first orbit under eta at K = 128 is the padded K = 64 orbit, with residual 1.29 x 10^-7.
Its rate is 2.60 x 10^-10 below the run 10 rate, under T.

## From run 8 to run 10

run10_shift.py rates twelve rows, A to L, and each row changes one setting of the row above.
Row A repeats run 8 as logged, row F repeats run 9 and row L repeats run 10.
Their ln kappa less the logged values are -2.13 x 10^-13, -1.24 x 10^-13 and 0.
Run 8 took the saddle Hessian at the step h0 = 0.0379 Bohr and the orbit Hessians at h8 = 0.0214 Bohr.
Run 9 took both at h9, which is 1.87 x 10^-9 Bohr above h8.
The last column names the part of ln kappa that moved most, with its change.

| Row | Change | ln kappa | Change from the row above | Largest contribution |
| --- | --- | --- | --- | --- |
| A | run 8 as logged | 6.6676335 | | |
| B | saddle Hessian at h8 | 6.6203407 | -4.73 x 10^-2 | saddle factor, -4.7 x 10^-2 |
| C | both Hessians at h9 | 6.6203407 | 5.60 x 10^-9 | saddle factor, 3.9 x 10^-9 |
| D | SCC accuracy of run 9 | 6.6203373 | -3.36 x 10^-6 | saddle factor, -2.2 x 10^-6 |
| E | run 9 orbit | 6.6203376 | 2.34 x 10^-7 | time-translation factor, 2.2 x 10^-7 |
| F | run 9 grid, run 9 as logged | 6.6203375 | -2.16 x 10^-8 | fluctuation determinant, -2.2 x 10^-8 |
| G | central difference at h* | 6.5903188 | -3.00 x 10^-2 | saddle factor, -2.2 x 10^-2 |
| H | five-point difference at h* | 6.5898432 | -4.76 x 10^-4 | saddle factor, -3.6 x 10^-4 |
| I | SCC accuracy a = eta | 6.5898446 | 1.36 x 10^-6 | saddle factor, 9.2 x 10^-7 |
| J | saddle refined at a = eta | 6.5879605 | -1.88 x 10^-3 | action, -1.9 x 10^-3 |
| K | run 10 surrogate orbit | 6.5879602 | -2.82 x 10^-7 | fluctuation determinant, -2.7 x 10^-7 |
| L | run 10 grid, run 10 as logged | 6.5879602 | 2.37 x 10^-9 | fluctuation determinant, 2.4 x 10^-9 |

From run 8 to run 9 ln kappa falls by 4.7296 x 10^-2.
Row B moves it by -4.7293 x 10^-2, all in the saddle factor.
Rows C to F together move it by -3.14 x 10^-6.
From run 9 to run 10 ln kappa falls by 3.24 x 10^-2.
Row G moves it by -3.00 x 10^-2 when both Hessians take the step h*.
Of that, -2.18 x 10^-2 is in the saddle factor and -8.20 x 10^-3 in the fluctuation determinant.
The five-point stencil of row H adds -4.76 x 10^-4.
Row J takes the saddle refined at a = eta, with its energy and Hessian.
Its energy is 5.97 x 10^-7 Eh below the stored saddle energy.
ln kappa falls by 1.884 x 10^-3, and the action term gives -1.885 x 10^-3 of that.
With beta = 3157.75 / Eh, that term differs from beta times the energy change by 5.1 x 10^-16.

From run 8 to run 10 ln kappa falls by 7.97 x 10^-2.
Only the finite-difference Hessians change in rows B, C, G and H.
Those four rows give 97.6 percent of the fall, and row J gives 2.4 percent.
The other six rows together move ln kappa by -2.07 x 10^-6.

Run 9 stopped its searches once the residual fell under eta = 10^-6.
One Newton step with true Hessians takes the residual of the run 9 direct orbit from 3.34 x 10^-7 to 1.21 x 10^-9.
At the settings of row F the step raises ln kappa by 1.32 x 10^-8.
In run 9 the surrogate rate was 6.87 x 10^-8 below the direct rate.

In both run 10 searches, K = 64 is the highest rung at which Newton crossed eta.
The surrogate search starts that rung at a residual of 2.57 x 10^-5.
Its first orbit under eta has residual 1.21 x 10^-9, and its final orbit 9.86 x 10^-11.
At the certified nq and M, the first orbit rates 6.10 x 10^-10 above the final one, under T.
The first direct orbit under eta is already the final orbit, with residual 8.14 x 10^-13.

The shift run spends 1620561 gradients in 1176 s.

## Cost

The main run and the bead reference call tblite from eight forked worker processes, one per logical CPU.
Each worker has one thread.
The surrogate fit, its Hessians and the Newton linear algebra run in the main process.
The table gives the gradients and wall seconds of each stage of the two runs.
The rate rows cover the three ladders of each certificate.
The probes row covers the step, SCC and orbit probes, the direct-orbit rate and the first orbit under eta.
The search and rate rows leave out the cache checks, and the start-to-finish row of the main run includes them.

| Stage | Gradients | Seconds |
| --- | --- | --- |
| nine rungs of the bead reference | 1867864 | 619 |
| reference probes | 4498938 | 1561 |
| bead reference, start to finish | | 2181 |
| direct search | 58475 | 21.0 |
| surrogate search | 2817 | 608 |
| surrogate rate | 893364 | 1667 |
| direct rate | 893876 | 2400 |
| probes | 1591103 | 2010 |
| main run, start to finish | | 6707 |

Both orbits go through the same rate stage.
For the surrogate orbit it costs 893364 gradients, 317 times the surrogate search.

### Timed searches

run10_timing.py runs each search six times, each in a fresh process with tblite in that process and one thread.
Repeat i runs the direct search first when i is even and the surrogate search first when i is odd.
The stages are wall seconds inside the search.
tblite is the time inside tblite calls.
The surrogate fit is the assimilation of each rung's nodes, the length search and the resolvable step.
The surrogate Hessian stage computes the posterior Hessians at the nodes that carry none from the rung before.
Newton linear algebra is the bordered solve of each step.
Other is the search less those four stages.
Process is the wall time of the whole process, from its start to its exit.
The median of the six sorted samples is (s_3 + s_4)/2, and the interquartile range (IQR) is s_5 - s_2.

| Stage | Direct, median (IQR) s | Surrogate, median (IQR) s |
| --- | --- | --- |
| tblite | 152 (0.429) | 7.38 (0.0233) |
| surrogate fit | 0 (0) | 597 (2.20) |
| surrogate Hessian | 0 (0) | 5.57 (0.0541) |
| Newton linear algebra | 0.682 (4.03 x 10^-3) | 0.761 (4.38 x 10^-3) |
| other | 0.417 (7.60 x 10^-3) | 0.288 (4.12 x 10^-3) |
| search | 153 (0.438) | 610 (2.17) |
| process | 153 (0.440) | 611 (2.17) |

Median against median, the direct search runs 3.99 times faster.
tblite takes 152 s of the 153 s of the direct search.
The surrogate fit takes 597 s of the 610 s of the surrogate search, and tblite takes 7.38 s.

| K | Direct, median (IQR) s | Surrogate, median (IQR) s | Surrogate fit, median (IQR) s |
| --- | --- | --- | --- |
| 2 | 1.68 (5.91 x 10^-3) | 0.551 (3.14 x 10^-3) | 0.0307 (5.61 x 10^-4) |
| 4 | 6.10 (0.0304) | 0.710 (3.64 x 10^-3) | 0.0316 (7.82 x 10^-4) |
| 8 | 5.33 (0.0286) | 2.13 (8.31 x 10^-3) | 0.142 (1.68 x 10^-3) |
| 16 | 9.91 (0.0787) | 1.64 (0.0251) | 0.755 (0.0214) |
| 32 | 18.7 (0.0729) | 6.54 (0.0842) | 5.08 (0.0516) |
| 64 | 36.9 (0.145) | 128 (1.30) | 126 (1.32) |
| 128 | 74.0 (0.136) | 471 (3.38) | 465 (3.39) |

The fit grows with the training set.
At K = 64 it takes 126 s with 191 rows, and at K = 128 it takes 465 s with 311 rows.
At both rungs the length search runs Brent's search, with 43 and 45 evaluations.

Every repeat gives the same orbits as repeat 0 and as the main run, bit for bit, for both methods.
run10/logs/timing/summary.json keeps every sample under raw and the statistics under stats.
Its identity entry keeps the sha256 of every orbit file.
Each repeat keeps its search record and log under r0 to r5.

## Changes from run 9

- The bar comes from the bead reference in data/malo-bead-reference.json, with its command, commit and hardware.
- The budget adds the Hessian step, the charge accuracy and the orbit convergence to the three ladders.
- The grid and section ladders take the noise-floor bound unless their last three steps share a sign and contract.
- The path ladder runs at the certified nq and M.
- The charge accuracy is a = eta, and the gradient noise is measured at that accuracy.
- The Hessian step follows from the measured noise and G5.
- Newton runs to rho instead of eta.
- The run 9 logs sit in run9/logs, and no commit after run 8 changes run8/logs.
- The resolvable step of the surrogate comes from the largest feature stretch over every training row.
- The rigid modes are ranked at the rounding level of their QR factor.
- The mirror search runs over every element, and for malonaldehyde its order does not change.
- The cache check evaluates every node of the top rung and every frame of the certified grid again.
- The Hill tail counts each exterior Matsubara index once, which moves only sections with M <= 19.

A first run 10 main run used the run 6 resolvable step.
That step divides the length by the median feature stretch over at most 16 rows.
It puts round-off floors on the stretch and the nugget.
The run was stopped during its probes when that rule was replaced.
In that run the K = 128 surrogate fit kept 309 rows.
Its length search stopped at the edge of its bracket after 4 evaluations, in 59.7 s.
With the new rule the fit keeps 311 rows, and the edge test favours the inner point.
Brent's search then takes 45 evaluations, in 469 s.
The length scale moves by a relative 4.8 x 10^-8 between the two fits.
The surrogate rate of the stopped run is 2.47 x 10^-11 below the recorded one.

## Records

run10/logs/inputs.json and inputs-arrays.json record the inputs.
data/malo-bead-reference.json and run10/logs/reference.txt record the bead reference.
run10/logs/run.txt logs the main run, and summary.json records its rates, probes and budget.
The search records and their orbit files sit beside them.
run10/logs/shift records the chain from run 8 to run 10.
run10/logs/timing records the timed repeats, and its summary keeps the sha256 of every repeat's orbit file.
The inputs, the bead reference and the main run were made again after the arrays moved from npz files to JSON.
Each value matches the run before that change bit for bit.
The only differences are the names of the two files that moved and of two keys.
The keys run9_bar and within_run9_bar are now run8_bar and within_run8_bar.

## Tests

The series adds four test files under python/tests.
From the repository root, with one thread, they run with

```
PYTHONPATH=python:python/gpr_optim/instanton/spectral python3 -m pytest --noconftest -v --cov=python/gpr_optim/instanton \
  python/tests/test_instanton_fdstep.py python/tests/test_instanton_banded.py \
  python/tests/test_instanton_hill_exterior.py python/tests/test_instanton_rigid_rank.py
```

| File | Tests | Subject |
| --- | --- | --- |
| test_instanton_fdstep.py | 12 | finite-difference Hessians, ECnoise and the five-point step |
| test_instanton_banded.py | 10 | banded half-ring algebra against dense determinants and solves |
| test_instanton_hill_exterior.py | 21 | exterior Matsubara pair sums of the Hill tail against the closed-form sum |
| test_instanton_rigid_rank.py | 5 | rank of the rigid-mode bases of linear and bent molecules |

All 48 tests pass, and they cover 28 percent of the 2834 statements under python/gpr_optim/instanton.

## Hardware

The machine is an Intel Xeon, family 6, model 207, stepping 2.
It has 8 cores and one thread per core, at 2400 MHz.
The hypervisor is the Kernel-based Virtual Machine.
Caches are L1d 384 KiB, L1i 256 KiB, L2 16 MiB and L3 320 MiB.
Memory is 47.1 GiB.
The kernel is Linux 6.12.94+.
The interpreter is CPython 3.12.3 with NumPy 2.5.4, SciPy 1.18.1 and tblite 0.8.0.
OpenMP, OpenBLAS, MKL and NumExpr each use one thread.

## Reproduction

From the repository root, on eight logical CPUs, one run after another:

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 bench/instanton_gp/run10_inputs.py
python3 bench/instanton_gp/reference_ladder.py
python3 bench/instanton_gp/run10_case.py main
python3 bench/instanton_gp/run10_shift.py
python3 bench/instanton_gp/run10_timing.py --repeats 6
```

Each script reads the records of the scripts before it.
