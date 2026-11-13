# Crate usage

gpridge calls minimage, linkcell, readcon-core, rgmin, rgsaddle, and rgpot
through their public C ABIs and C++ RAII headers. The rows below are the
places that wrap coordinates, build neighbour lists, read or write
structures, take an optimiser step, or evaluate a potential. ChemGP is
not a source of methods: farthest-point subsets, the EMD trust distance,
HOD, and random Fourier features are already in this tree.

Status is **replaced** when the call is the library, **kept** when the
local code is a different job, and **blocked** when the public API does
not cover the call. Blocked rows name the signature in
[upstream-requests.md](upstream-requests.md).

| Place | Crate | Status |
| --- | --- | --- |
| `gpr/auxiliary/MinImage.h:PairBox::displacement` | minimage `mi_displacement_euclidean`, `mi_displacement_euclidean_pbc` | Replaced. A zero cell stays the Cartesian difference and does not call `mi_*`. |
| `gpr/auxiliary/MinImage.h:uniqueImageRadius` | minimage | Kept. No `mi_*` query returns the inscribed-sphere radius of the periodic rows. |
| `gpr/auxiliary/MinImage.h:cellIsVacuumBox`, `cellIsMicLattice`, `zeroOpenAxes` | minimage | Kept. The 25 Å Baker vacuum box is an oracle convention, not a lattice. Open axes are zero rows because that is how every distance consumer reads a periodicity mask. |
| `gpr/auxiliary/Distance.cpp:inverseDistancesToPoint`, `inverseDistancesBetween`, `dist_at`, `dist_at_vec` | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/Distance.cpp:mindist_interatomic` | minimage via `PairBox`; linkcell `knearest` | Kept for the search. Distances are `mi_*`. `lc_knearest` has no periodicity mask and counts a periodic image of the source atom, which this minimum does not. |
| `gpr/auxiliary/Gradient.cpp:calculateGradientBetweenMovingAtoms`, `calculateGradientBetweenMovingAndFrozenAtoms`, `accumulateFarFieldDerivatives` | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/InternalCoordinates.cpp` bond, angle, and torsion lengths | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/FarField.h:farFieldDifference` | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/PairCutoff.cpp:radialPairFeatures` | linkcell via `cutoffNeighbors`, then minimage for the vector | Replaced. |
| `gpr/auxiliary/CutoffNeighbors.cpp:cutoffNeighbors` | linkcell `pairs_within` when every axis is periodic | Replaced for a full cell. |
| `gpr/auxiliary/CutoffNeighbors.cpp:cutoffNeighbors` | linkcell | Blocked for an open axis. `pairs_within` takes a full `lc_cell`. The open-axis list is the vesin ABI already linked from rgpot. `lc_vesin_neighbors` forwards that case by dlopening `libvesin.so` instead of the linked library. |
| `gpr/neb/PairSplineModel.cpp:minimumSeparation`, `rebuildList` | minimage via `PairBox` | Replaced. The orthorhombic `std::round` wrap is gone. Off a half-edge the two agree within 1e-14. At a negative half-edge the squared length still agrees and the vector is minimage's negative image. |
| `gpr/neb/IDPP.cpp:pairOffset`, `idppEnergy` | minimage via `PairBox` | Replaced. |
| `gpr/neb/NEBPath.cpp` band tangents and springs | minimage via `PairBox` | Replaced for the displacement. The spring law stays here. |
| `gpr/covariance_functions/AdditivePairKernel.cpp` | minimage via `PairBox` | Replaced. |
| `gpr/ml/gp/PairLocalKernel.cpp` | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/IRAAlign.cpp` | minimage via `PairBox` | Replaced for the displacement. The alignment is not a minimage job. |
| `managers/io/ReadConLoader.cpp:cellMatrixFromLengthsAndAngles` | minimage `mi_cell_from_con_box` | Replaced for a non-orthogonal CON box. Kept for angles that compare equal to 90: `mi_cell_from_con_box` evaluates `cos(pi/2)` and those leftovers fail `cellIsVacuumBox`. |
| `managers/io/ReadConLoader.cpp:loadAtomsConfigurationFromFrame` | readcon-core | Replaced. Positions, masses, ids, and the cell come from `CFrame`. |
| `main.cpp` and `main_neb.cpp:loadCon` | readcon-core `rkr_read_first_frame` | Replaced. There is no second CON parser. |
| `main_neb.cpp` CON writers | readcon-core `rkr_writer_extend` | Replaced. |
| `managers/io/ChemfilesManager.cpp` | readcon-core | Kept. chemfiles reads and writes the non-CON formats. readcon-core is the CON path. |
| `gpr/ml/GaussianProcessRegression.cpp:selectHyperparameterOptimizer` | rgmin `RgminScg`, `RgminOpt` | Replaced when `USE_RGMIN` is on, which is the default. |
| `gpr/ml/gp/INLA.cpp` mode search | rgmin | Replaced. |
| `gpr/ml/gp/Optimize.cpp:annealMapStage` | anneal | Replaced when the anneal stage is enabled. anneal is not reimplemented here. |
| `gpr/optimization/RgminStep.h:RgminStep` | rgmin `rgmin_solver_search_direction` | Replaced. The dimer translation uses it. |
| `gpr/dimer/SphereRotation.h` | rgmin on `RGMIN_MANIFOLD_SPHERE` | Replaced. |
| `gpr/neb/RgLbfgsEngine.h` | rgmin | Replaced for `--neb-band-engine rg-lbfgs`. |
| `gpr/neb/GPNEB.cpp` rgsaddle band session | rgsaddle | Replaced when the band engine is one of the rgsaddle kinds. |
| `gpr/optimization/LBFGS.cpp:twoLoopRecursion` | rgmin `lbfgs_direction` | Left to `improve/api-docs`. That branch replaces it with rgmin `feat/lbfgs-direction` `0e9277d2`. This branch does not edit it. |
| `gpr/neb/GPNEB.cpp:GlobalLBFGSOptimizer::getStep` and the two inner band L-BFGS loops | rgmin | Left with `twoLoopRecursion`, same as the row above. |
| `gpr/ml/SCG.h`, `gpr/ml/MapLBFGS.h` | rgmin | Kept for a build with `use_rgmin` disabled. The enabled build does not select them. |
| `gpr/potentials/RgpotFactory.cpp` | rgpot | Replaced. LJ, Morse, ZBL, xtb, UMA, and the other registered potentials are `rgpot` types. |
| `gpr/potentials/AnalyticalPotentials.h:lj_energy_gradient`, `muller_brown_energy_gradient`, LEPS | rgpot | Kept. These are the uncutoff cluster LJ and the two analytic surfaces used by the C API and the tests. `rgpot::LJPot` is a cutoff pair potential, and rgpot has no Muller-Brown or LEPS surface. |

## Counts

Geometry that used to be a private orthorhombic wrap is checked against
that wrap in `PairBoxPeriodicity.OrthorhombicRoundAgreesOffTheHalfEdge`
(absolute difference at most 1e-14) and against an integer-image search
in `PairBoxPeriodicity.TriclinicTiltedAndSmallCellsMatchEnumeration`.
`ReadConLoaderTest.TriclinicLengthsMatchMinimageAndTheOldExpansion`
requires the CON matrix to match `mi_cell_from_con_box` bit for bit and
the previous expansion within 1e-14. On the pinned minimage 0.2.0
(`3abded515f2e3d0af40d8816a533a2941b1a36cf`) the 4×5×6 Å, 90/100/110
degree box matched the previous expansion with a worst absolute
difference of 0.

Published gprn counts are the runs whose argv is
`results/gpridge-0.5.0-*/<set>/<cell>/<stage>/gprn.argv.json` in the
Zenodo archive `gpridge-jcim-repro-2026.10.29.tar.gz`, executed as
written. Birkholz certificate indices are the saddle stage of that
tree. Those argv files are the run: image count, seed chain, oracle
path, and wall limit included. This tree does not restate them.
