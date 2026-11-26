`scripts/codegen/radial_kernel_jets.py` now runs only under the SymPy release
it pins (`PINNED_SYMPY_VERSION`, the version `pixi.lock` resolves) and exits 77,
a Meson skip, under any other version or without SymPy, so
`test_radial_kernel_jets_codegen` no longer depends on the host's SymPy.
`test_radial_kernel_jets_sympy_gate` exercises both the pass and the skip path
without SymPy and fails if the pin and `pixi.lock` disagree.
