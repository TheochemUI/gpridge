The periodic local band mode runs from Python.
`NEBMode.GP_LOCAL` and the `gp_local_*` options, the cell, the fixed atoms and the convergence force norm are fields of `GPNEBConfig`, and `gpr_optim.GPLocalBand` takes two ASE endpoints with `FixAtoms` constraints and a calculator.
On the Pt(111) heptamer pair of the periodic example with ASE's Morse calculator it converges in 20 calls against 442 for the true-force band, with barriers 1.6e-5 eV apart.
