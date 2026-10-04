Add the direct-versus-engine parity check for UMA. `tests/data/engine_parity`
holds geometries (Baker and Birkholz reactants, products and saddles) with the
energy and forces the compiled-in backend gave; `test_engine_parity` checks the
engine plugin against them at 1e-10 eV and eV/A, and `engine_parity --compare`
evaluates both backends in one process. `scripts/engine_parity_skeleton.py`
writes the geometry skeletons.
