# GPRidge.jl

Julia bindings for the installed `libgpridge` C library.
The solvers stay in that library.

Set `GPRIDGE_LIBRARY` to the shared library, or let pkg-config
find `gpridge` through `PKG_CONFIG_PATH`. `libgpridge` also
needs `librgpot` from the same directory; the module loads that
dependency itself.

A failed library call throws `GPRidgeError`. `message` is the C
`gpr_last_error_message()`.

```julia
using GPRidge
GPRidge.version()
```
