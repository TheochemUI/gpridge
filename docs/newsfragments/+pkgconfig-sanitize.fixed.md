A build with `b_sanitize` now writes the same `-fsanitize=` list into the `Libs` field of `gpr_optim.pc`.
A program that links the sanitized library through pkg-config then links the sanitizer runtime as well.
