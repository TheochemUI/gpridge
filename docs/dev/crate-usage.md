# Crate usage

gpridge calls minimage, linkcell, readcon-core, rgmin, rgsaddle, and rgpot
through their public C ABIs and C++ RAII headers. The table lists the
places that wrap coordinates, build neighbour lists, read or write
structures, take an optimiser step, or evaluate a potential. ChemGP is
not a source of methods: farthest-point subsets, the EMD trust distance,
HOD, and random Fourier features are already in this tree.

Status is **replaced** when the call is the library, **kept** when the
local code is a different job, and **blocked** when the public API does
not cover the call. Blocked rows name the signature in
[upstream-requests.md](upstream-requests.md). No row is blocked at this
revision.

| Place | Crate | Status |
| --- | --- | --- |
| `gpr/auxiliary/MinImage.h:PairBox::displacement` | minimage `minimage_displacement_euclidean`, `minimage_displacement_euclidean_pbc` | Replaced. A zero cell stays the Cartesian difference and does not call `mi_*`. |
| `gpr/auxiliary/MinImage.h:uniqueImageRadius` | minimage `minimage_unique_image_radius` | Replaced. The 25 Å vacuum box still returns zero before the call: that check is the Baker convention. |
| `gpr/auxiliary/MinImage.h:cellIsVacuumBox`, `cellIsMicLattice`, `zeroOpenAxes` | minimage | Kept. The 25 Å Baker vacuum box is an oracle convention, not a lattice. Open directions are zero rows because that is how every distance consumer reads a periodicity mask. |
| `gpr/auxiliary/Distance.cpp:inverseDistancesToPoint`, `inverseDistancesBetween`, `dist_at`, `dist_at_vec` | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/Distance.cpp:mindist_interatomic` | minimage via `PairBox`; linkcell `knearest` | Kept for the search. Distances are `mi_*`. `lc_knearest` has no periodicity mask and counts a periodic image of the source atom, which this minimum does not. |
| `gpr/auxiliary/Gradient.cpp:calculateGradientBetweenMovingAtoms`, `calculateGradientBetweenMovingAndFrozenAtoms`, `accumulateFarFieldDerivatives` | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/InternalCoordinates.cpp` bond, angle, and torsion lengths | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/FarField.h:farFieldDifference` | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/PairCutoff.cpp:radialPairFeatures` | linkcell via `cutoffNeighbors`, then minimage for the vector | Replaced. |
| `gpr/auxiliary/CutoffNeighbors.cpp:cutoffNeighbors` | linkcell `pairs_open`, `pairs_within_pbc` | Replaced. A fully open cell is `pairs_open`. A periodicity mask is `pairs_within_pbc`. The list is the same enumeration the cutoff test checks. |
| `gpr/neb/PairSplineModel.cpp:minimumSeparation`, `rebuildList` | minimage via `PairBox` | Replaced. The orthorhombic `std::round` wrap is gone. Off a half-edge the two agree within 1e-14. At a negative half-edge the squared length still agrees and the vector is minimage's negative image. |
| `gpr/neb/NEBPath.cpp` IDPP, S-IDPP, inverse-distance and collective seeds | rgsaddle `rgsaddle_idpp_fixed_path`, `rgsaddle_sidpp_alternating_path`, `rgsaddle_sidpp_alternating_inverse_distance_path` | Replaced. rgsaddle is required and linked. The collective seed is the alternating path with the insertion stage skipped. `--sidpp-geodesic` is that inverse-distance blend, not `rgsaddle_geodesic_path`. |
| `gpr/neb/NEBPath.cpp` band tangents and springs | minimage via `PairBox` | Replaced for the displacement. The spring law stays here. |
| `gpr/covariance_functions/AdditivePairKernel.cpp` | minimage via `PairBox` | Replaced. |
| `gpr/ml/gp/PairLocalKernel.cpp` | minimage via `PairBox` | Replaced. |
| `gpr/auxiliary/IRAAlign.cpp` | minimage via `PairBox` | Replaced for the displacement. The alignment is not a minimage job. |
| `managers/io/ReadConLoader.cpp:cellMatrixFromLengthsAndAngles` | minimage `minimage_cell_from_con_box_exact` | Replaced. An angle that compares equal to 90 degrees is an exact zero cosine, so the 25 Å Baker box stays a diagonal. |
| `managers/io/ReadConLoader.cpp:loadAtomsConfigurationFromFrame` | readcon-core | Replaced. Positions, masses, ids, and the cell come from `CFrame`. |
| `drivers/gprd/Problem.cpp` and `drivers/gprn/Setup.cpp:loadCon` | readcon-core `rkr_read_first_frame` | Replaced. There is no second CON parser. |
| `drivers/gprn/Output.cpp` CON writers | readcon-core `rkr_writer_extend` | Replaced. |
| `managers/io/ChemfilesManager.cpp` | readcon-core | Removed. readcon-core is the structure I/O path, and reads the non-CON formats with its chemfiles feature. |
| `gpr/ml/GaussianProcessRegression.cpp:selectHyperparameterOptimizer` | rgmin `RgminScg`, `RgminOpt` | Replaced. SCG selects rgmin SCG. MAP_LBFGS selects rgmin L-BFGS. |
| `gpr/ml/gp/INLA.cpp` mode search | rgmin | Replaced. |
| `gpr/ml/gp/Optimize.cpp:annealMapStage` | anneal | Replaced when the anneal stage is enabled; the linked `anneal` crate executes the stage directly. |
| `gpr/optimization/RgminStep.h:RgminStep` | rgmin `rgmin_solver_search_direction` | Replaced. The dimer translation uses it. |
| `gpr/dimer/SphereRotation.h` | rgmin on `RGMIN_MANIFOLD_SPHERE` | Replaced. |
| `gpr/neb/RgLbfgsEngine.h` | rgmin | Replaced for `--neb-band-engine rg-lbfgs`. |
| `gpr/neb/GPNEB.cpp` rgsaddle band session | rgsaddle | Replaced when the band engine is one of the rgsaddle kinds. The library is linked either way; the engine stays opt-in. |
| `gpr/irc/IRCDriver.cpp` | rgsaddle `rgsaddle_irc_create`, `rgsaddle_irc_step`, `rgsaddle_irc_set_direction`, `rgsaddle_irc_set_lengths` | Replaced. The Morokuma step and the extended length update are the linked library, called through `RgsaddleClient`. A rejected ABI tag, or a build without the length controls, throws and does not step locally. |
| `gpr/optimization/LBFGS.cpp:twoLoopRecursion` | rgmin `rgmin_lbfgs_direction` | Replaced. The direction is the same two-loop: `q` starts at `-g` and `H0` is the caller's. Pairs go in through `rgmin_lbfgs_pairs_push_rho`. A pair that call declines is omitted. A failed call throws `rgmin_last_error()` and does not run another two-loop. |
| `gpr/neb/GPNEB.cpp:GlobalLBFGSOptimizer::getStep` and the two inner band L-BFGS loops | rgmin | Replaced. They call `twoLoopRecursion`. |
| `gpr/ml/SCG.h`, `gpr/ml/MapLBFGS.h` | rgmin `RgminScg`, `RgminOpt` | Replaced. The in-tree files are deleted. SCG mode selects rgmin SCG and MAP_LBFGS selects rgmin L-BFGS. |
| `gpr/potentials/RgpotFactory.cpp` | rgpot | Replaced. LJ, Morse, ZBL, UMA, and the other registered potentials are `rgpot` types. |
| `gpr/potentials/AnalyticalPotentials.h:lj_energy_gradient`, `muller_brown_energy_gradient`, LEPS | rgpot | Kept. These are the uncutoff cluster LJ and the two analytic surfaces used by the C API and the tests. `rgpot::LJPot` is a cutoff pair potential, and rgpot has no Muller-Brown or LEPS surface. |

## Counts

Geometry that used to be a private orthorhombic wrap is checked against
that wrap in `PairBoxPeriodicity.OrthorhombicRoundAgreesOffTheHalfEdge`
(absolute difference at most 1e-14) and against an integer-image search
in `PairBoxPeriodicity.TriclinicTiltedAndSmallCellsMatchEnumeration`.
`ReadConLoaderTest.TriclinicLengthsMatchMinimageAndTheOldExpansion`
requires the CON matrix to match `minimage_cell_from_con_box_exact` bit for bit
and the previous expansion within 1e-14, for the 4x5x6 Å, 90/100/110
degree box. The pinned minimage is `a65d6ff7` (`subprojects/minimage.wrap`).

Published gprn counts are the runs whose argv is
`results/gpridge-0.5.0-*/<set>/<cell>/<stage>/gprn.argv.json` in the
Zenodo archive `gpridge-jcim-repro-2026.10.29.tar.gz`, executed as
written. Birkholz certificate indices are the saddle stage of that
tree. Those argv files are the run: image count, seed chain, oracle
path, and wall limit included. This tree does not restate them.
