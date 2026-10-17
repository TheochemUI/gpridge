C API errors carry their cause: an allocation failure returns
`GPR_ERR_ALLOC`, an LP64 index limit `GPR_ERR_SIZE_LIMIT`, an invalid
argument `GPR_ERR_INVALID_ARG` and an oracle that fails past the bound of the
search `GPR_ERR_ORACLE`, where 0.3.0 returned `GPR_ERR_INTERNAL` for all four.
Every failing call leaves a message; several returned a bare code. A callback
that writes a non-finite energy or force is a rejected trial in the dimer and
NEB searches and ends `gpr_minimize`, which trained on the value before.
