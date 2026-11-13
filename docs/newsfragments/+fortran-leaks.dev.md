The Fortran Muller-Brown example and the Fortran search and handle ownership tests no longer leak under LeakSanitizer.
gfortran does not finalize a function result that a defined assignment copies into an array, so the ownership test now assigns the `AtomsConfig` constructor result to a scalar first.
