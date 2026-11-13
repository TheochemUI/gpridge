# Small-data prior

The surrogate is least useful on the first few oracle rows. These notes
record what the literature actually says, what this branch measures, and
what was left alone.

## Literature

Koistinen, Dagbjartsdóttir, Ásgeirsson, Vehtari and Jónsson, J. Chem.
Phys. 147, 152720 (2017), place the next true evaluation at the largest
posterior uncertainty of a GP nudged elastic band. Koistinen, Maras,
Vehtari and Jónsson, J. Chem. Theory Comput. 15, 6738 (2019),
DOI 10.1021/acs.jctc.9b00692, is the same acquisition on an atomic GP.
Garrido Torres, Jennings, Hansen, Boes and Bligaard, Phys. Rev. Lett.
122, 156001 (2019), do the same in CatLearn (ML-NEB): one image per
outer iteration, chosen by the surrogate uncertainty. gpridge's GP-OIE
loop is that rule. It does not invent a mean.

Denzel and Kästner, J. Chem. Theory Comput. 14, 5777 (2018),
DOI 10.1021/acs.jctc.8b00708, walk a saddle on a GP built from energies
and gradients only, and take the curvature from the surrogate. Meyer
and Hauser, J. Chem. Phys. 152, 084112 (2020), DOI 10.1063/1.5144603,
and Meyer, Schmuck and Hauser, J. Chem. Theory Comput. 15, 6513 (2019),
compare GP band optimizers. The practical lesson carried into this
codebase is that a wrong curvature along a soft mode is missing data
along that mode. The dimer already measures that curvature
(`AtomicDimer::directionalCurvatureUncertainty`) once a spectrum exists.
It does not spend the first acquisitions on it.

Delta-learning (Ramakrishnan, Dral, Rupp and von Lilienfeld, J. Chem.
Theory Comput. 11, 2087 (2015), DOI 10.1021/acs.jctc.5b00099) trains on
the residual of a cheap baseline. Kennedy and O'Hagan, Biometrika 87, 1
(2000), write the expensive code as ρ times a cheap code plus a
discrepancy GP. Le Gratiet's recursive co-kriging and Perdikaris,
Raissi, Damianou, Lawrence and Karniadakis, Proc. R. Soc. A 473,
20160751 (2017), extend that to several fidelities and to a nonlinear
map. A deterministic analytic potential has no noise, so a second GP on
it adds nothing: the autoregressive model collapses to ρ m(x) + δ(x),
which is delta-learning with a fitted scale.

## What this branch adds

`--gp-rgpot-prior-mean` (default off) subtracts ρ m(x) and adds it back
at prediction, on the same residual hook as the ZBL and Morse means, for
every single-ended and double-ended search. m is the heterogeneous
Lennard-Jones pair from rgpot's public kernel `rgpot_lj_pair`. The atom
diameter is the Cordero radius placed so the pair minimum is at the
covalent sum. ρ is the least-squares scale of the centered training
energies onto m, refit when the residual is formed. A flat or non-finite
scale stays disengaged and the ZBL or Morse mean, if requested, remains.
An engaged scale replaces those means; they are not stacked.

EMT is not the mean. Its parameter set is a metal, and the Baker and
Birkholz cells are molecules. A quadratic built from the endpoint
Hessian is not a potential rgpot ships; see `upstream-requests.md`.
Transfer of hyperparameters from another reaction, and reuse of an
endpoint-relaxation trajectory, need that trajectory to be an rgpot
evaluation the search already holds. The published cells start from
relaxed endpoints and a band archive. The saddle argv already passes
`--gp-seed-archive` for that archive. Seeding inducing points in
internal coordinates is not a second code path.

## Measurement

Each cell is the published argv in the Zenodo archive
(`results/gpridge-0.5.0-baker-r1/baker/<cell>/band/gprn.argv.json`, and
for Birkholz `.../saddle/gprd.argv.json`). Paths are relocated onto the
archive. The launcher is `mpirun -np 4`, matching `--ntasks=4`. Oracle
path, image count, seed and wall are whatever that argv writes. Baker
certificates are the band stencil (`validate_saddle.py`,
`n_imaginary`). Birkholz certificates are the saddle stage.

The flag stays off. On Baker 01_hcn it was added once, with the scale
fit before the residual mean and variance are taken. The baseline
finishes in 25 oracle calls, 0.511 s, index 1. With the flag the same
argv was still unconverged at outer 897 and 864 oracle calls, and was
stopped. That is enough to reject it: a kept change has to lower the
total and leave every certificate first order. A second GP on the
analytic Lennard-Jones potential was not built. The scale ρ is already
the Kennedy–O'Hagan coefficient, and it did not help.

The deposited Grignard and oxirane `pos.con` files are already under
0.0514221 eV/Å, so the saddle argv returns at the start (one image
evaluation) and the dimer total is dominated by the Cartesian stencil
the argv requests. The develop figures 724 and 747 are the cost of a
search from a geometry that is not this deposit.

| cell | stage | calls | wall (s) | index |
| --- | --- | ---: | ---: | ---: |
| 01_hcn | band | 25 | 0.511 | 1 |
| 02_hcch | band | 32 | 0.893 | 1 |
| 03_h2co | band | 92 | 2.864 | 1 |
| 04_ch3o | band | 31 | 0.898 | 1 |
| 05_cyclopropyl | band | 58 | 3.151 | 1 |
| 06_bicyclobutane | band | 47 | 2.520 | 1 |
| 08_formyloxyethyl | band | 45 | 2.295 | 1 |
| 09_parentdielsalder | band | 46 | 6.532 | 1 |
| 10_tetrazine | band | 28 | 1.139 | 1 |
| 11_trans_butadiene | band | 22 | 0.989 | 1 |
| 12_ethane_h2_abstraction | band | 83 | 5.456 | 1 |
| 13_hf_abstraction | band | 33 | 1.306 | 1 |
| 14_vinyl_alcohol | band | 39 | 1.188 | 1 |
| 15_hocl | band | 28 | 0.842 | 1 |
| 16_h2po4_anion | band | 34 | 1.231 | 1 |
| 17_claisen | band | 44 | 3.991 | 1 |
| 18_silylene_insertion | band | 40 | 2.803 | 1 |
| 19_hnccs | band | 81 | 3.654 | 1 |
| 20_hconh3_cation | band | 46 | 1.319 | 1 |
| 21_acrolein_rot | band | 35 | 1.571 | 1 |
| 22_hconhoh | band | 31 | 1.213 | 1 |
| 23_hcn_h2 | band | 40 | 1.398 | 1 |
| 24_h2cnh | band | 33 | 0.986 | 1 |
| 25_hcnh2 | band | 60 | 2.447 | 1 |
| 11_grignard | saddle | 236 | 0.895 | 1 |
| 16_oxirane | saddle | 168 | 0.519 | 1 |

Calls are `Oracle calls (to convergence)` on the band and
`Oracle calls (dimer total)` on the saddle. Wall is the driver's
`Elapsed time`. Grignard dimer total includes a 223-call stencil
(23.236 s of measurement); oxirane includes a 163-call stencil
(8.826 s). The search itself stopped on the first image.
