Exact posterior-mean gradients, Hessian-vector products and Hessians for
radial (SE, Matérn 3/2, Matérn 5/2) expansions with energy and gradient
observations, computed by four interchangeable methods (hand-derived,
derived symbolically in SymPy with common-subexpression elimination,
hyper-dual and jet forward-mode AutoDiff) behind one interface, with a
deterministic operation counter. The generated
coefficients are reproduced by `scripts/codegen/radial_kernel_jets.py`,
which the test suite checks against the committed header.
