`GPRidge.jl` loads on Julia 1.13. It stopped with `TypeError: in ccall library name, expected Symbol`, because every call named the library through an expression, which Julia 1.13 no longer accepts.
