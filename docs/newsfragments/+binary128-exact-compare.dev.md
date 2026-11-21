The exact binary128 oracles of the directed-rounding, Ozaki and training
product tests order and take magnitudes of `__float128` values from their
encodings (`tests/support/ExactBinary128.h`) instead of with relational
operators or `fabsq`. Those operators call the soft-float `__lttf2` family,
which the Rust staticlibs on the test link line also define, with a 32-bit
return where libgcc's `CMPtype` is 64-bit on x86-64. Whichever archive the
linker met first decided the result, so a GCC build could fail 2568
assertions of "Directed binary64 operations bound every edge case", and the
Ozaki `absError` could return a negative error that passed every tolerance.
The test objects no longer reference those symbols.
