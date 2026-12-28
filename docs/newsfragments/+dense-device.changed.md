The cuSOLVER backend uses the shared host kernels for small factors and
narrow triangular solves. Dense benchmarks identify the path taken for
each operation. Explicit device inverses still use cuSOLVER for the
factor and every correction.
