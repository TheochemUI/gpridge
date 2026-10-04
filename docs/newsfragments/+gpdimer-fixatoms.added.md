`GPDimer` honours `ase.constraints.FixAtoms`: the fixed atoms are the frozen
atoms of the dimer's atoms configuration, the dimer's coordinates,
observations and orientation cover the moving atoms only, and the fixed atoms
come back with exactly the coordinates they went in with. Any other constraint
type, or a constraint that fixes every atom, raises `ValueError`.
