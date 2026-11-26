# GPRidge.jl

Julia bindings for the installed `libgpr_optim` C library.
The solvers stay in that library.

Set `GPR_OPTIM_LIBRARY` to the shared library, or let pkg-config
find `gpr_optim` through `PKG_CONFIG_PATH`. `libgpr_optim` also
needs `librgpot` from the same directory; the module loads that
dependency itself.

A failed library call throws `GPRidgeError`. `message` is the C
`gpr_last_error_message()`.

```julia
using GPRidge
GPRidge.version()
```
