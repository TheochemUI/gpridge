The suite builds the C API from strict C99, runs Muller-Brown NEB and dimer
searches through the C, Fortran and Python bindings with failing oracles,
checks the exported C functions against their record, checks the Cap'n Proto
ordinals, reads the HDF5 band datasets back bit for bit, and fails when the
Python stubs and the extension disagree. One page per binding sits under
`docs/orgmode/bindings`.
